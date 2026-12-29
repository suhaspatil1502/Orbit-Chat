"""Behavior checks with generated answers. No teacher forcing or answer lookup."""
import argparse
import csv
from pathlib import Path
from chat import Chat
from examples import TOPICS, HERO, PLACES, NAMES, article, location, reserved, generate
from language import pieces
from tune import practice


def evaluate(model, dest):
    bot = Chat(model, seed=3)
    rows = []
    expected_new = set()
    def record(group, q, reply, expected, ok):
        rows.append((group, q, reply, expected, int(ok)))

    for names, (answer, detail) in TOPICS:
        # This frame does not occur in the question templates.
        q = 'Explain ' + names[0] + ' to a beginner.'
        expected_new.add(tuple(pieces(q, True)))
        a = bot.generate(q)
        record('rephrased', q, a, answer, a == answer)
        follow = 'Can you show an example?'
        b = bot.generate(follow, (q, a))
        record('followup', q + ' / ' + follow, b, detail, b == detail)
    for hero in HERO:
        for place in PLACES:
            if not reserved(hero, place):
                continue
            q = f'Write a story about {article(hero)}{hero} {location(place)}.'
            expected_new.add(tuple(pieces(q, True)))
            a = bot.generate(q)
            need = f'{article(hero).capitalize()}{hero} {location(place)} '
            record('story', q, a, need + '...', a.startswith(need) and a.endswith('.') and a.count('.') >= 2)
    for name in NAMES:
        q = f'My name is {name}.'
        a = bot.generate(q)
        b = bot.generate('What is my name?', (q, a))
        record('name', q + ' / What is my name?', b, name, name in pieces(b))
    for x in range(10):
        for y in range(10):
            q = f'{x}+{y}'
            a = bot.generate(q)
            expected = f'{x} + {y} = {x+y}.'
            record('addition', q, a, expected, a == expected)
    # Verify that the rephrased and held-out story prompts never occur in the run.
    collisions = set()
    info = bot.info
    while info is not None:
        source = practice if 'previous_run' in info else generate
        for q, _, prev in source(info['examples'], info['seed']):
            for msg in ([q, prev[0]] if prev else [q]):
                words = tuple(pieces(msg, True))
                if words in expected_new:
                    collisions.add(words)
        info = info.get('previous_run')
    with dest.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['test', 'message(s)', 'generated', 'target', 'pass'])
        writer.writerows(rows)
    print('Step', bot.info['step'], '  Greedy decoding. Results written to', dest)
    print('Matching training prompts in rephrased and story sets:', len(collisions))
    for name in sorted(set(r[0] for r in rows)):
        group = [r[-1] for r in rows if r[0] == name]
        print(f'{name:<15s} {sum(group):>3d} / {len(group):<3d}')
    if collisions:
        print('Overlapping prompts:', sorted(collisions))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=Path('orbit.npz'))
    p.add_argument('--out', type=Path, default=Path('results.csv'))
    args = p.parse_args()
    evaluate(args.model, args.out)
