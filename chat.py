"""Command-line chat with Orbit. No server, network client or data files needed."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from pathlib import Path
import argparse
import numpy as np
from language import Codec, render, END, UNK
from model import Transformer, softmax


def choose(logits, temperature, rng):
    scores = logits.copy()
    scores[:END] = -np.inf  # never emit role markers, padding or UNK
    if temperature <= 0:
        return int(np.argmax(scores))
    best = np.argsort(-scores, kind='stable')[:12]
    prob = softmax(scores[best].astype(np.float64) / temperature)
    return int(rng.choice(best, p=prob))


class Chat:
    def __init__(self, path, seed=None):
        self.model, self.info = Transformer.load(path)
        self.codec = Codec(self.model.vocab)
        self.rng = np.random.default_rng(seed)

    def generate(self, question, previous=None, temperature=0.0, max_tokens=48):
        ids = self.codec.prompt(question, previous, self.model.c.context, max_tokens)
        result = []
        for _ in range(max_tokens):
            nxt = choose(self.model.logits(ids)[-1], temperature, self.rng)
            if nxt == END:
                break
            ids.append(nxt)
            result.append(self.model.vocab[nxt])
        return render(result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=Path(__file__).with_name('orbit.npz'))
    p.add_argument('--temperature', type=float, default=0.45)
    p.add_argument('--seed', type=int)
    p.add_argument('--ask', help='Send one prompt and exit.')
    args = p.parse_args()
    bot = Chat(args.model, args.seed)
    if args.ask:
        print(bot.generate(args.ask, temperature=args.temperature))
        return
    print(f'Orbit  |  {bot.model.count:,} parameters  |  offline')
    print('Try "What is attention?" then "Give me an example".')
    print('Use /new to clear context, /temp 0 for greedy decoding, /quit to exit.')
    previous = None
    while True:
        try:
            q = input('\nYou > ').strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q in {'/quit', '/exit'}:
            break
        if q == '/new':
            previous = None
            print('Context cleared.')
            continue
        if q.startswith('/temp'):
            try:
                value = float(q.split()[1])
                if not 0 <= value <= 1.5:
                    raise ValueError
                args.temperature = value
                print('Temperature', value)
            except (ValueError, IndexError):
                print('Use /temp followed by a number from 0 to 1.5.')
            continue
        unknowns = bot.codec.question(q).count(UNK)
        if unknowns:
            print(f'[{unknowns} unknown token(s) in your message. The reply may be unreliable.]')
        if len(bot.codec.encode(q, True)) > 38:
            print('[Using the last 38 tokens of your message.]')
        reply = bot.generate(q, previous, args.temperature)
        print('Orbit >', reply)
        previous = (q, reply)


if __name__ == '__main__':
    main()
