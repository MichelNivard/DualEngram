"""Small CPU invariants for the scaled model. Run python test_network.py."""

import unittest
from copy import deepcopy

import torch
from torch.nn import functional as F

from network import Config, Model, RowRMS, build_optimizers, suffixes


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


if __name__ == "__main__":
    unittest.main(verbosity=2)
