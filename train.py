"""Train Orbit from random weights using only NumPy and the local examples."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import argparse
import csv
import math
import time
import random
import numpy as np
from model import Config, Transformer, AdamW
from language import Codec, vocabulary, END, UNK
from examples import generate, lexicon


def batch_stream(codec, n, batch_size, seed, context, source=generate):
    """Group similar lengths within a shuffled pool to reduce padding."""
    stream = source(n * batch_size, seed)
    rng = random.Random(seed + 31)
    while n:
        groups = min(64, n)
        pool = []
        for _ in range(groups * batch_size):
            question, answer, prev = next(stream)
            answer_ids = codec.encode(answer) + [END]
            if UNK in answer_ids:
                raise ValueError("New answer token missing from vocabulary. " + answer)
            if len(answer_ids) > 48:
                raise ValueError("Use at most 47 tokens per answer. " + answer)
            prompt = codec.prompt(question, prev, context, 48)
            pool.append((len(prompt) + len(answer_ids) - 1, prompt, answer_ids))
        pool.sort(key=lambda row: row[0])
        order = list(range(groups))
        rng.shuffle(order)
        for group in order:
            rows = pool[group*batch_size:(group+1)*batch_size]
            shape = (batch_size, rows[-1][0])
            ids = np.zeros(shape, np.int32)
            targets = np.full(shape, -1, np.int32)
            weights = np.ones(shape, np.float32)
            for i, (stop, prompt, answer) in enumerate(rows):
                ids[i, :stop] = prompt + answer[:-1]
                start = len(prompt) - 1
                targets[i, start:stop] = answer
                # The first answer token has to identify the request without a hint.
                weights[i, start] = 3.
            yield ids, targets, weights
        n -= groups


def run(args):
    model = Transformer(vocabulary(lexicon()), Config(dim=args.dim, heads=args.heads,
                        hidden=args.hidden, loops=args.loops), seed=args.seed)
    print('Random initialization.')
    fit(model, args)


def fit(model, args, source=generate, prior=None):
    if min(args.batch, args.steps, args.lr, args.save_every) <= 0:
        raise ValueError('Steps, learning rate, batch and saving interval must be positive')
    cfg = model.c
    codec = Codec(model.vocab)
    optimizer = AdamW(model)
    print(f'{model.count:,} parameters, {len(model.vocab)} tokens, {cfg.loops} passes.')
    out = args.output.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    log = out.with_suffix('.csv')
    print('Saving to', out, flush=True)
    warmup = min(150, max(1, args.steps // 12))
    batch_iter = batch_stream(codec, args.steps, args.batch, args.seed, cfg.context, source)
    start = time.perf_counter()
    items, total, history = 0, 0, []
    with log.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['step', 'seconds', 'learning_rate', 'weighted_train_loss', 'train_token_accuracy', 'reply_tokens_seen'])
        for step, (x, y, w) in enumerate(batch_iter, 1):
            phase = max(0, step - warmup) / max(1, args.steps - warmup)
            lr = args.lr * min(step / warmup, 1) * (.1 + .9 * (.5 + .5 * math.cos(phase * math.pi)))
            loss, accuracy, grad = model.loss_grad(x, y, w)
            optimizer.update(grad, lr)
            items += x.shape[0]
            total += int((y >= 0).sum())
            history.append((loss, accuracy))
            if step == 1 or step % 100 == 0 or step == args.steps or step % args.save_every == 0:
                avg, acc = np.mean(history, axis=0)
                history.clear()
                elapsed = time.perf_counter() - start
                print(f'{step:5d}  {elapsed:6.1f}s   loss {avg:.4f}   token accuracy {acc:.3%}   lr {lr:.6f}', flush=True)
                writer.writerow([step, round(elapsed, 2), round(lr, 8), round(avg, 6), round(acc, 6), total])
                f.flush()
            if step % args.save_every == 0 or step == args.steps:
                info = dict(step=step, examples=items, reply_tokens=total, seed=args.seed,
                            batch=args.batch, lr=args.lr, train_loss=float(avg), train_accuracy=float(acc))
                if prior:
                    info['previous_run'] = prior
                tmp = out.with_suffix('.saving')
                model.save(tmp, info)
                tmp.replace(out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps', type=int, default=5200)
    p.add_argument('--batch', type=int, default=14)
    p.add_argument('--lr', type=float, default=0.003)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--dim', type=int, default=128)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--hidden', type=int, default=256)
    p.add_argument('--loops', type=int, default=3)
    p.add_argument('--output', type=Path, default=Path('my_model.npz'))
    p.add_argument('--save-every', type=int, default=500)
    run(p.parse_args())
