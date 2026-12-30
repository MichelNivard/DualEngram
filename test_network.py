"""Small CPU invariants for the scaled model. Run python test_network.py."""

import io
import unittest
from copy import deepcopy
from dataclasses import asdict, replace

import torch
from network import Config, Model, RowRMS, build_optimizers, suffixes
from torch.nn import functional as F


class NetworkTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(173)
        torch.set_num_threads(1)
        self.cfg = Config(
            vocab=64,
            width=32,
            depth=2,
            heads=4,
            context=16,
            bos=63,
            buckets=71,
            token_dim=8,
            sentence_dim=16,
        )
        self.x = torch.tensor([[63, 2, 1, 3, 5, 6, 8, 63, 3, 1, 2]])
        self.feat = torch.randn(4, 16)
        self.feat[0] = 0
        self.idx = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 2]])

    def test_sizes(self):
        with torch.device("meta"):
            net = Model(Config())
        print(
            "Default parameters",
            sum(p.numel() for p in net.dense_parameters()),
            "token table entries",
            net.slots.weight.numel(),
        )
        self.assertEqual(net.slots.weight.nbytes, 2684354816)
        self.assertTrue(99e6 < sum(p.numel() for p in net.dense_parameters()) < 103e6)

    def test_boundaries(self):
        a, s = suffixes(self.x, 63, 71)
        self.assertEqual(
            a[0, :4].gt(0).tolist(), [[False, False], [False, False], [True, False], [True, True]]
        )
        for i in [7, 8]:
            self.assertEqual(a[0, i].tolist(), [0, 0])
        b, t = suffixes(self.x[:, 7:], 63, 71)
        torch.testing.assert_close(a[:, 7:], b)
        torch.testing.assert_close(s[:, 7:][b != 0], t[b != 0])

    def test_future_and_gate(self):
        model = Model(self.cfg).eval()
        with torch.no_grad():
            model.slots.weight[1:].normal_()
            full = model(self.x, self.feat, self.idx)
            bytoken = model(self.x, self.feat[self.idx])
            torch.testing.assert_close(full, bytoken)
            torch.testing.assert_close(full, model(self.x, self.feat[1:], self.idx - 1))
            younger = model(self.x[:, :6], self.feat, self.idx[:, :6])
            torch.testing.assert_close(full[:, :6], younger)
            off = model(self.x)
            zero = model(self.x, torch.zeros_like(self.feat), self.idx)
            torch.testing.assert_close(off, zero)
            torch.testing.assert_close(off[:, :4], full[:, :4])
            self.assertFalse(torch.allclose(off[:, 4:], full[:, 4:]))
            y = torch.roll(self.x, -1, 1)
            y[:, -1] = -100
            torch.testing.assert_close(
                model(self.x, self.feat, self.idx, y), F.cross_entropy(full[0], y[0])
            )

    def test_optimizer_coverage_all_arms(self):
        reference = None
        for tok in (True, False):
            for sent in (True, False):
                self.cfg.token, self.cfg.sentence = tok, sent
                torch.manual_seed(119)
                m = Model(self.cfg)
                if reference is None:
                    reference = deepcopy(m.blocks.state_dict())
                for k, v in reference.items():
                    torch.testing.assert_close(v, m.blocks.state_dict()[k])
                opts = build_optimizers(m)
                self.assertCountEqual(
                    [id(p) for o in opts for g in o.param_groups for p in g["params"]],
                    [id(p) for p in m.parameters()],
                )
                for _ in range(2):
                    m.zero_grad(set_to_none=True)
                    loss = m(self.x, self.feat, self.idx, self.x.roll(-1, -1))
                    loss.backward()
                    if tok:
                        self.assertTrue(m.slots.weight.grad.is_sparse)
                    for opt in opts:
                        opt.step()
                    self.assertTrue(torch.isfinite(loss))
                if tok:
                    self.assertEqual(m.slots.weight[0].abs().sum(), 0)
                    self.assertGreater(m.slots.weight.abs().sum(), 0)

    def test_repeated_touches_and_resume(self):
        t = torch.nn.Embedding(11, 3, sparse=True, dtype=torch.bfloat16)
        t.weight.data.zero_()
        opt = RowRMS(t.weight, lr=0.1)
        t(torch.tensor([2, 2, 5])).sum().backward()
        opt.step()
        v = opt.state[t.weight]["v"]
        self.assertEqual(v[2], 4)
        self.assertEqual(v[5], 1)
        self.assertEqual(v.count_nonzero(), 2)
        self.assertEqual(t.weight.count_nonzero(), 6)
        v[0] = 0.123456
        copy = RowRMS(t.weight, lr=0.2)
        copy.load_state_dict(opt.state_dict())
        torch.testing.assert_close(v, copy.state[t.weight]["v"], atol=0, rtol=0)


class LearnedSentenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(773)
        torch.set_num_threads(1)
        self.cfg = Config(
            vocab=48,
            width=24,
            depth=2,
            heads=3,
            context=12,
            bos=47,
            buckets=11,
            token_dim=4,
            sentence_dim=8,
            learned_rows=13,
        )
        self.ids = torch.tensor([[47, 2, 4, 9, 3, 5, 6, 8, 47, 8, 2]])
        self.indices = torch.tensor([[-1, -1, 0, 0, 0, 1, 1, 1, -1, -1, 2]])
        # Local queries address nonadjacent global slots. The first repeats
        # row 2, the second includes a zero-weight neighbor, the third is inert.
        self.rows = torch.tensor([[2, 2, 7, 0], [4, 13, 9, 0], [3, 5, 6, 12]], dtype=torch.int32)
        self.weights = torch.tensor(
            [[0.25, 0.25, 0.5, 0.0], [0.37, 0.63, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
        )
        self.plan = (self.rows, self.weights)
        self.labels = self.ids.roll(-1, -1)

    def test_validation_initialization_and_legacy_configs(self):
        for invalid in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                replace(self.cfg, learned_rows=invalid)
        with self.assertRaises(ValueError):
            replace(self.cfg, sentence=False)
        old = asdict(self.cfg)
        old.pop("learned_rows")
        for token in (False, True):
            torch.manual_seed(45)
            old["token"] = token
            legacy = Model(Config(**old))
            state = torch.random.get_rng_state()
            self.assertFalse(hasattr(legacy, "sentence_slots"))
            with self.assertRaises(ValueError):
                legacy(self.ids, self.plan, self.indices)
            torch.manual_seed(45)
            m = Model(replace(self.cfg, token=token))
            self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
            for k, v in legacy.state_dict().items():
                self.assertTrue(torch.equal(v, m.state_dict()[k]))
            table = m.sentence_slots
            self.assertEqual(tuple(table.weight.shape), (14, 8))
            self.assertTrue(table.sparse)
            self.assertEqual(table.padding_idx, 0)
            self.assertEqual(table.weight.dtype, torch.bfloat16)
            self.assertFalse(table.weight.count_nonzero())
            self.assertTrue(torch.equal(m(self.ids, self.plan, self.indices), legacy(self.ids)))
            self.assertNotIn(id(table.weight), {id(p) for p in m.dense_parameters()})
            optimizers = build_optimizers(m, token_lr=0.021)
            self.assertCountEqual(
                [id(p) for opt in optimizers for g in opt.param_groups for p in g["params"]],
                [id(p) for p in m.parameters()],
            )
            opt = optimizers[-1]
            self.assertIsInstance(opt, RowRMS)
            self.assertIs(opt.param_groups[0]["params"][0], table.weight)
            self.assertEqual(opt.param_groups[0]["initial_lr"], 0.021)

    @torch.no_grad()
    def test_fp32_mixture_and_causal_masks(self):
        m = Model(self.cfg).eval()
        table = m.sentence_slots.weight
        table[1:].normal_()
        expected = (table[self.rows].float() * self.weights.unsqueeze(-1)).sum(dim=1)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = m._read_sentence_slots(*self.plan)
        self.assertEqual(actual.dtype, torch.float32)
        self.assertTrue(torch.equal(actual, expected))
        full = m(self.ids, self.plan, self.indices)
        dense = m(self.ids, expected, self.indices)
        self.assertTrue(torch.equal(full, dense))
        self.assertFalse(torch.allclose(full, m(self.ids)))
        torch.testing.assert_close(full[:, :2], m(self.ids)[:, :2])
        torch.testing.assert_close(
            full[:, -1:], m(self.ids, self.plan, self.indices, last_only=True)
        )
        # Future queries can be changed without affecting earlier token logits.
        table[4].normal_()
        table[13].normal_()
        changed = m(self.ids, self.plan, self.indices)
        torch.testing.assert_close(changed[:, :5], full[:, :5])
        self.assertFalse(torch.allclose(changed[:, 5:8], full[:, 5:8]))
        masked = torch.full_like(self.indices, -1)
        self.assertTrue(torch.equal(m(self.ids, self.plan, masked), m(self.ids)))
        empty = (self.rows[:0], self.weights[:0])
        self.assertTrue(torch.equal(m(self.ids, empty, masked), m(self.ids)))
        with self.assertRaises(ValueError):
            m(self.ids, (self.rows[:, 1:], self.weights), self.indices)

    def test_sparse_gradient_updates_only_weighted_rows(self):
        for token in (False, True):
            model = Model(replace(self.cfg, token=token))
            table = model.sentence_slots.weight
            optimizer = build_optimizers(model)[-1]
            active = torch.tensor([2, 4, 7, 13])
            for _ in range(2):
                model.zero_grad(set_to_none=True)
                before = table.detach().clone()
                loss = model(self.ids, self.plan, self.indices, self.labels)
                loss.backward()
                self.assertTrue(table.grad.is_sparse)
                grad = table.grad.float().coalesce()
                self.assertTrue(torch.equal(grad.indices()[0], active))
                # Both appearances of row 2 contribute the same total as row 7.
                torch.testing.assert_close(grad.values()[0], grad.values()[2])
                optimizer.step()
                changed = (table != before).any(1).nonzero().flatten()
                self.assertTrue(torch.equal(changed, active))
            state = optimizer.state[table]["v"]
            self.assertEqual(state.dtype, torch.float32)
            self.assertTrue(torch.equal(state.nonzero().flatten(), active))
            before = table.detach().clone()
            rms_before = state.clone()
            model.zero_grad(set_to_none=True)
            inert = (self.rows, torch.zeros_like(self.weights))
            model(self.ids, inert, self.indices, self.labels).backward()
            optimizer.step()
            self.assertTrue(torch.equal(table, before))
            self.assertTrue(torch.equal(state, rms_before))

    def test_learned_checkpoint_and_next_update(self):
        m = Model(self.cfg)
        opts = build_optimizers(m)

        def advance(net, optimizers):
            net.zero_grad(set_to_none=True)
            loss = net(self.ids, self.plan, self.indices, self.labels)
            loss.backward()
            for opt in optimizers:
                opt.step()
            return loss.detach()

        advance(m, opts)
        buf = io.BytesIO()
        torch.save((asdict(self.cfg), m.state_dict(), [opt.state_dict() for opt in opts]), buf)
        buf.seek(0)
        cfg, state, saved = torch.load(buf, weights_only=True)
        other = Model(Config(**cfg))
        other.load_state_dict(state, strict=True)
        restored = build_optimizers(other)
        for opt, tensors in zip(restored, saved):
            opt.load_state_dict(tensors)
        self.assertEqual(restored[-1].state[other.sentence_slots.weight]["v"].dtype, torch.float32)
        self.assertTrue(torch.equal(advance(m, opts), advance(other, restored)))
        for key, value in m.state_dict().items():
            self.assertTrue(torch.equal(value, other.state_dict()[key]), key)


if __name__ == "__main__":
    unittest.main(verbosity=2)
