"""Optional second stage. Continue the same model with additional chat examples."""
import argparse
from pathlib import Path
from train import fit
import random
from model import Transformer
from language import vocabulary
from examples import read_rows, TOPICS, generate, sample, CUSTOM, FOLLOW, UNSUPPORTED

MORE = list(read_rows('practice.txt'))
INTRO = ['explain the idea of {}', 'what exactly does {} mean', 'briefly describe {}',
         'could you explain {}', 'tell me how {} works', 'please help me understand {}',
         'give me a simple definition of {}', 'how would you describe {}',
         'explain the concept of {}', 'describe {} in one sentence', 'what do we mean by {}',
         'help me learn about {}', 'what is the meaning of {}', 'can you describe {}',
         "what's a {}", "what's {}", 'what is {} in machine learning', 'tell me something about {}',
         'give a short note on {}', 'give me a short explanation of {}', 'i want to know about {}',
         'how do you define {}', 'can you tell me about {}', 'what is {} in computer science',
         'what is this {}', 'i am new to {}', 'tell me about a {}', 'explain {} clearly']
GOAL = 'Collect chat examples, split them into tokens and initialize a small Transformer. Train it to predict reply tokens and test it on new questions.'
TASKS = ['a chatbot', 'a chat bot', 'my own chatbot', 'a generative ai model', 'ai',
         'an ai assistant', 'my own ai', 'my own ai model', 'an llm', 'a language model',
         'a model', 'my model', 'an ai chatbot', 'a model for chat', 'a transformer']
OTHERS = ['what do you know about {}', 'what is the meaning of {}', 'what is a {}',
          'tell me about {}', 'can you explain {}', 'explain {} to me', 'who is {}',
          'what is the {} of {}', 'how can i {}', 'what is the best {}', 'what is my {}',
          'can you {} me a {}', 'where is {}', 'how much is {}', 'i need {}', 'do you know {}',
          'i want to {}', 'write a {}', 'make a {}', 'what is {}', 'what are the {}',
          'calculate {}', 'is {} a {}', 'how does {} work', 'tell me the {}', 'can you {}']


def practice(n, seed):
    rng = random.Random(seed + 9848)
    choose = rng.choice
    baseline = generate(n, seed)
    for _ in range(n):
        p = rng.random()
        last = None
        if CUSTOM and rng.random() < min(.2, .025 + len(CUSTOM) / 400):
            yield choose(CUSTOM)
            continue
        if p < .57:
            yield next(baseline)
            continue
        if p < .70:
            names, replies = choose(MORE)
            q, a = choose(names), choose(replies)
        elif p < .79:
            nouns, replies = choose(TOPICS)
            q, a = choose(INTRO).format(choose(nouns)), replies[0]
            if rng.random() < .15:
                last = (q, a)
                q, a = choose(FOLLOW), replies[1]
        elif p < .85:
            q = choose(['can you ', 'how to ', 'i want to ', 'help me ', 'how do i ', 'how can i ', ''])
            q += choose(['make ', 'build ', 'create ', 'train ', 'develop ']) + choose(TASKS)
            q += choose([' like chatgpt', ' like you', ' without api', ' like gemini', ' like claude',
                        ' from scratch', ' from scratch without api', ' in python', '', ''])
            a = GOAL
        elif p < .92:
            unknown = ' '.join(['~'] * rng.randint(1, 4))
            q = choose(OTHERS).format(unknown, unknown)
            a = choose(UNSUPPORTED)
        elif p < .96:
            q, a, last = sample(rng, 'sum')
        else:
            q, a, last = sample(rng, 'chat')
        if last is None and rng.random() < .28:
            pq, pa, _ = sample(rng, choose(['explain', 'chat', 'memory', 'story']))
            last = (pq, pa)
        yield q, a, last


def added_text():
    for names, replies in MORE:
        for q in names:
            for a in replies:
                yield q, a
    for q, a, prev in practice(7000, 775):
        yield q, a
    for q, a, prev in CUSTOM:
        yield q, a
        if prev:
            yield prev


def extend(original, seed):
    """Preserve all old token IDs and weights. Initialize only new rows and columns."""
    old = len(original.vocab)
    more = sorted(set(vocabulary(added_text())) - set(original.vocab))
    model = Transformer(original.vocab + more, original.c, seed)
    for k, value in original.weights.items():
        if k == 'embed':
            model.weights[k][:old] = value
        elif k == 'readout':
            model.weights[k][:, :old] = value
        else:
            model.weights[k][:] = value
    return model


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, default=Path('base.npz'))
    p.add_argument('--output', type=Path, default=Path('my_tuned_model.npz'))
    p.add_argument('--steps', type=int, default=1850)
    p.add_argument('--batch', type=int, default=12)
    p.add_argument('--lr', type=float, default=0.0008)
    p.add_argument('--seed', type=int, default=107)
    p.add_argument('--save-every', type=int, default=500)
    args = p.parse_args()
    if args.base.resolve() == args.output.resolve():
        p.error("Please choose a separate output file to keep the input model.")
    previous, info = Transformer.load(args.base)
    fit(extend(previous, args.seed), args, practice, info)
