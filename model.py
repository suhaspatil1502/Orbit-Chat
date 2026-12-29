"""Orbit. A small causal Transformer, including its derivatives, in NumPy."""
from dataclasses import dataclass, asdict
import json
import numpy as np


@dataclass
class Config:
    dim: int = 128
    heads: int = 4
    hidden: int = 256
    loops: int = 3
    context: int = 128

    def __post_init__(self):
        if min(asdict(self).values()) < 1 or self.dim % (2 * self.heads):
            raise ValueError("The width of each head must be a positive even number.")


def rms(x, scale):
    inv = 1 / np.sqrt((x * x).mean(axis=-1, keepdims=True) + 1e-5)
    unit = x * inv
    return unit * scale, (unit, inv)


def rms_grad(dy, cache, scale):
    unit, inv = cache
    grad = dy * scale
    dx = (grad - unit * (grad * unit).mean(axis=-1, keepdims=True)) * inv
    return dx, (dy * unit).sum(axis=0)


def softmax(x):
    prob = np.exp(x - x.max(axis=-1, keepdims=True))
    return prob / prob.sum(axis=-1, keepdims=True)


def rotate(x, cos, sin):
    """Apply RoPE to adjacent coordinate pairs. Negating sin gives its transpose."""
    out = np.empty_like(x)
    a, b = x[..., 0::2], x[..., 1::2]
    out[..., 0::2] = a * cos - b * sin
    out[..., 1::2] = a * sin + b * cos
    return out


class Transformer:
    def __init__(self, vocab, config=None, seed=42, dtype=np.float32):
        self.c = c = config or Config()
        self.dtype = dtype
        self.vocab = list(vocab)
        self.weights = w = {}
        self.head_dim = h = c.dim // c.heads
        self.scale = dtype(h ** -0.5)
        phase = np.outer(np.arange(c.context), 10000.0 ** (-np.arange(0, h, 2) / h))
        self.cos, self.sin = np.cos(phase).astype(dtype), np.sin(phase).astype(dtype)
        self.mask = np.triu(np.full((c.context, c.context), -np.inf, dtype=dtype), 1)
        rng = np.random.default_rng(seed)

        def matrix(rows, cols, std):
            return rng.normal(0, std, (rows, cols)).astype(dtype)

        d, f = c.dim, c.hidden
        w['embed'] = matrix(len(vocab), d, 0.09)
        w['depth'] = matrix(c.loops, d, 0.02)
        # The entire attention and feed-forward block is shared by all passes.
        w['att_norm'] = np.ones(d, dtype=dtype)
        w['qkv'] = matrix(d, 3*d, 0.7 / np.sqrt(d))
        w['out'] = matrix(d, d, 0.25 / np.sqrt(d))
        w['ff_norm'] = np.ones(d, dtype=dtype)
        w['gate_up'] = matrix(d, 2*f, 0.7 / np.sqrt(d))
        w['down'] = matrix(f, d, 0.25 / np.sqrt(f))
        w['final_norm'] = np.ones(d, dtype=dtype)
        w['readout'] = matrix(d, len(vocab), 0.06)

    @property
    def count(self):
        return sum(t.size for t in self.weights.values())

    def _unroll(self, ids, training):
        """ids is [batch, time]. Flatten independent operations to [batch*time, width]."""
        b, t = ids.shape
        c, w = self.c, self.weights
        if t > c.context or t < 1:
            raise ValueError("Sequence outside context window")
        x = w['embed'][ids.reshape(-1)]
        tape = []
        cos, sin = self.cos[:t], self.sin[:t]
        for depth in range(c.loops):
            x = x + w['depth'][depth]
            a, n1 = rms(x, w['att_norm'])
            # Split heads. Each head attends only to the current and earlier positions.
            q, k, v = (a @ w['qkv']).reshape(b, t, 3, c.heads, self.head_dim).transpose(2, 0, 3, 1, 4)
            q, k = rotate(q, cos, sin), rotate(k, cos, sin)
            scores = (q @ k.swapaxes(-2, -1)) * self.scale
            p = softmax(scores + self.mask[:t, :t])
            mix = (p @ v).transpose(0, 2, 1, 3).reshape(b*t, c.dim)
            x = x + mix @ w['out']
            z, n2 = rms(x, w['ff_norm'])
            gate, up = np.split(z @ w['gate_up'], 2, axis=1)
            sig = 1 / (1 + np.exp(-np.clip(gate, -50, 50)))
            f = (gate * sig) * up
            x = x + f @ w['down']
            if training:
                tape.append((n1, a, q, k, v, p, mix, n2, z, gate, sig, up, f))
        return x, tape

    def logits(self, ids):
        """All next-token logits. Simple full-prefix reference for the cached JS version."""
        array = np.asarray(ids, dtype=np.int32).reshape(1, -1)
        x, _ = self._unroll(array, False)
        return rms(x, self.weights['final_norm'])[0] @ self.weights['readout']

    def loss_grad(self, ids, targets, weights=None):
        """Cross-entropy for shifted targets. A target of -1 masks padding or prompt."""
        b, t = ids.shape
        c, w = self.c, self.weights
        x, tape = self._unroll(ids, True)
        idx = np.flatnonzero(targets.ravel() >= 0)
        if not len(idx):
            raise ValueError("No answer tokens to predict")
        target = targets.ravel()[idx]
        rows = np.arange(len(idx))
        importance = np.ones(len(idx), dtype=self.dtype) if weights is None else weights.ravel()[idx].astype(self.dtype)
        importance /= importance.sum()
        y, cache = rms(x[idx], w['final_norm'])
        p = softmax(y @ w['readout'])
        loss = -(importance * np.log(np.maximum(p[rows, target], 1e-30))).sum()
        accuracy = (p.argmax(axis=1) == target).mean()
        # For cross-entropy the derivative of the logits is p minus the one-hot label.
        p[rows, target] -= 1
        p *= importance[:, None]
        g = {key: np.zeros_like(value) for key, value in w.items()}
        g['readout'] = y.T @ p
        dx = np.zeros_like(x)
        dx[idx], g['final_norm'] = rms_grad(p @ w['readout'].T, cache, w['final_norm'])
        cos, sin = self.cos[:t], -self.sin[:t]
        # Backpropagate through depth, summing into the SAME set of block gradients.
        for depth in reversed(range(c.loops)):
            n1, a, q, k, v, p, mix, n2, z, gate, sig, up, f = tape.pop()
            g['down'] += f.T @ dx
            df = dx @ w['down'].T
            dgate = df * up * sig * (1 + gate * (1 - sig))
            dup = df * (gate * sig)
            dproj = np.concatenate((dgate, dup), axis=1)
            g['gate_up'] += z.T @ dproj
            dz, dn = rms_grad(dproj @ w['gate_up'].T, n2, w['ff_norm'])
            g['ff_norm'] += dn
            dx += dz
            g['out'] += mix.T @ dx
            dm = (dx @ w['out'].T).reshape(b, t, c.heads, self.head_dim).transpose(0, 2, 1, 3)
            dv = p.swapaxes(-2, -1) @ dm
            dp = dm @ v.swapaxes(-2, -1)
            ds = (dp - (dp * p).sum(axis=-1, keepdims=True)) * p * self.scale
            dq = rotate(ds @ k, cos, sin)
            dk = rotate(ds.swapaxes(-2, -1) @ q, cos, sin)
            dqkv = np.stack((dq, dk, dv), axis=1).transpose(0, 3, 1, 2, 4).reshape(b*t, 3*c.dim)
            g['qkv'] += a.T @ dqkv
            da, dn = rms_grad(dqkv @ w['qkv'].T, n1, w['att_norm'])
            g['att_norm'] += dn
            dx += da
            g['depth'][depth] = dx.sum(axis=0)
        # Each occurrence contributes, including repeated words in one sentence.
        np.add.at(g['embed'], ids.reshape(-1), dx)
        return float(loss), float(accuracy), g

    def save(self, path, info=None):
        meta = json.dumps(dict(config=asdict(self.c), vocab=self.vocab, info=info or {}))
        with open(path, 'wb') as target:
            np.savez(target, metadata=meta, **self.weights)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as source:
            meta = json.loads(str(source['metadata']))
            model = cls(meta['vocab'], Config(**meta['config']))
            for key, value in model.weights.items():
                arr = source[key]
                if arr.shape != value.shape or not np.isfinite(arr).all():
                    raise ValueError("Invalid weight " + key)
                value[:] = arr
        return model, meta['info']


class AdamW:
    def __init__(self, model):
        self.w = model.weights
        self.m = {k: np.zeros_like(v) for k, v in self.w.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.w.items()}
        self.step = 0

    def update(self, grads, lr, clip=1.0, decay=0.02):
        self.step += 1
        b1, b2 = 0.9, 0.98
        norm = sum(float((g*g).sum()) for g in grads.values()) ** 0.5
        if not np.isfinite(norm):
            raise FloatingPointError("Nonfinite gradient")
        factor = min(1., clip / (norm + 1e-9))
        for k, param in self.w.items():
            grad = grads[k]
            grad *= factor
            self.m[k] *= b1
            self.m[k] += (1-b1) * grad
            self.v[k] *= b2
            self.v[k] += (1-b2) * (grad * grad)
            if param.ndim == 2:
                param *= 1 - lr * decay
            rate = lr * (1 - b2**self.step)**0.5 / (1 - b1**self.step)
            param -= rate * self.m[k] / (np.sqrt(self.v[k]) + 1e-8)
        return norm
