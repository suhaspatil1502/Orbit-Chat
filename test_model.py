"""Small deterministic numerical checks. Run python -m unittest -v."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from model import Transformer, Config, AdamW


class Tests(unittest.TestCase):
    def setUp(self):
        self.model = Transformer(list('abcdefghijk'), Config(8, 2, 12, 3, 12), dtype=np.float64)
        self.ids = np.array([[0, 1, 3, 3], [7, 7, 8, 4]])
        self.tgt = np.array([[-1, 3, 3, 2], [-1, 8, 4, -1]])

    def test_shared_block_gradient(self):
        m = self.model
        # Two-sided finite differences in random directions, across every tensor.
        rng = np.random.default_rng(100)
        wt = 0.3 + rng.random(self.ids.shape)
        _, _, g = m.loss_grad(self.ids, self.tgt, wt)
        for key, p in m.weights.items():
            orig = p.copy()
            for _ in range(2):
                delta = rng.normal(size=p.shape)
                delta /= np.linalg.norm(delta)
                h = 1e-5
                p[:] = orig + h * delta
                plus = m.loss_grad(self.ids, self.tgt, wt)[0]
                p[:] = orig - h * delta
                minus = m.loss_grad(self.ids, self.tgt, wt)[0]
                p[:] = orig
                self.assertAlmostEqual((plus - minus) / (2*h), (delta * g[key]).sum(), delta=2e-6, msg=key)

    def test_no_future_leak(self):
        x = self.model.logits([2, 3, 5, 6])
        y = self.model.logits([2, 3, 6, 0])
        np.testing.assert_allclose(x[:2], y[:2], atol=1e-9)
        self.assertGreater(np.max(abs(x[2:] - y[2:])), .001)

    def test_loss_ignores_padding(self):
        a = self.model.loss_grad(self.ids, self.tgt)
        b = self.model.loss_grad(np.pad(self.ids, ((0,0),(0,2))), np.pad(self.tgt, ((0,0),(0,2)), constant_values=-1))
        self.assertAlmostEqual(a[0], b[0])
        for key in a[2]:
            np.testing.assert_allclose(a[2][key], b[2][key], atol=1e-10)

    def test_fit(self):
        m = self.model
        opt = AdamW(m)
        before = m.loss_grad(self.ids, self.tgt)[0]
        for _ in range(50):
            loss, acc, g = m.loss_grad(self.ids, self.tgt)
            opt.update(g, 0.02)
        self.assertLess(loss, before / 10)
        self.assertEqual(acc, 1.)

    def test_checkpoint(self):
        with TemporaryDirectory() as d:
            path = Path(d) / 'temp.npz'
            self.model.save(path, dict(test=3))
            loaded, info = Transformer.load(path)
            self.assertEqual(info['test'], 3)
            self.assertEqual(loaded.count, self.model.count)
            np.testing.assert_allclose(loaded.logits([3,5,7]), self.model.logits([3,5,7]), atol=2e-6)


if __name__ == '__main__':
    unittest.main()
