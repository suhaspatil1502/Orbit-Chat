"""Training data only. No code from this module is used by either chat client."""
from pathlib import Path
from itertools import product
import json
import random

ROOT = Path(__file__).resolve().parent / 'data'


def read_rows(file):
    for line in (ROOT / file).read_text(encoding='utf-8').splitlines():
        if line.strip() and not line.startswith('#'):
            aliases, *answers = line.split('|')
            if not answers or any(not x for x in answers):
                raise ValueError(line)
            yield aliases.split(';'), answers


TOPICS = list(read_rows('topics.txt'))
CHAT = list(read_rows('chat.txt'))
ASK = ('{}', 'what is {}', 'what is {}', 'what is a {}', 'what is an {}', 'what are {}',
       'explain {}', 'tell me about {}', 'teach me {}', 'define {}', 'what does {} mean',
       'what is meant by {}', 'what is mean by {}', 'what do you mean by {}',
       'explain {} in simple words', 'explain a {}', 'how does {} work', 'how do {} work',
       'how does a {} work', 'what do you know about {}', 'can you explain {} to me',
       'what exactly is {}', 'can you teach me {}', 'i want to understand {}', '{} meaning',
       'explain {} from scratch', 'tell me what {} is', 'how {} works', 'what is the {}',
       'explain {} like i am a beginner', 'what is {} in ai', 'what is {} in simple terms')
FOLLOW = ('give me an example', 'give an example', 'give me example', 'give example', 'example',
          'show me an example', 'can you give me an example', 'for example', 'example please',
          'show an example', 'one example', 'tell me more', 'explain it simply', 'explain more',
          'any example', 'real life example', 'how does it work', 'can you give an example',
          'i did not understand', "i didn't understand", 'explain with an example', 'and an example')
DIRECT = ('give me an example of {}', 'example of {}', '{} example', 'give an example of {}',
          'show me an example of {}', 'give example for {}', 'give me a simple example of {}')
PREFIX = ('please ', 'hi ', 'can you ', 'hey orbit ', 'ok ', 'now ', 'so ', 'bro ', '~ ', 'hello ', 'orbit ')
SUFFIX = (' please', ' now', ' in simple words', ' simply', ' for me', ' in short', ' ~', ' for beginners', ' in detail')
NAMES = 'Suhas Asha Arjun Ravi Rahul Priya Neha Maya Sam Aditya Anu Ananya Alex Raj Riya Kiran Leo Sara Mia John Max Arya Rehan Sahil Zahid Alice Bob Aman Krishna Rohan Anil Nisha'.split()
COLORS = 'blue red green yellow white black pink orange purple silver gold brown violet'.split()
HERO = 'robot fox dragon cat dog bird rabbit astronaut wizard student tiger owl girl boy panda scientist mouse turtle'.split()
PLACES = 'moon forest city garden beach desert castle mountain river library ocean school village space'.split()
STORY = ['write a story', 'story', 'tell me a story', 'make up a story', 'write a short story',
         'write a tiny story', 'give me a story', 'tell a short story', 'a story', 'tell me a bedtime story',
         'tell me a short story', 'another story', 'write me a story', 'tell me another story']
ENDINGS = [
    ('found a tiny door under a stone.', 'Behind it was a map of tomorrow.'),
    ('caught a falling star.', 'It whispered a wish and the whole sky lit up.'),
    ('heard a song coming from a shell.', 'By morning the whole world was singing along.'),
    ('planted a silver seed.', 'By sunrise a tree of little lanterns had grown.'),
    ('built a boat from a paper map.', 'It sailed all the way to the edge of a dream.'),
    ('found a broken clock.', 'When it started ticking again, yesterday came back for one last dance.'),
    ('discovered a sleeping cloud.', 'A single tickle woke it up and filled the sky with rainbows.'),
    ('found a star with no light left.', 'One small act of kindness made it shine again.'),
    ('drew a door in the dust.', 'It opened into a room full of stars.'),
    ('found a bottle full of laughter.', 'One little shake made the whole world smile.')]
UNSUPPORTED = ("I don't know enough about that yet. Try asking about AI, coding or a short story.",
               "I'm not sure about that. Can you ask a short question about AI or programming?")
NAME_Q = ('what is my name', 'who am i', 'do you remember my name', "what's my name", 'do you know my name', 'my name')
COLOR_Q = ('what is my favorite color', 'what is my favourite colour', 'what color do i like', 'my favorite color', 'what colour do i like', 'what is my favourite color')
CUSTOM = []
if (ROOT / 'extra.jsonl').exists():
    for line in (ROOT / 'extra.jsonl').read_text(encoding='utf-8').splitlines():
        if line.strip():
            item = json.loads(line)
            CUSTOM.append((item['user'], item['assistant'], tuple(item['previous']) if item.get('previous') else None))


def article(noun):
    return 'an ' if noun[0] in 'aeiou' else 'a '


def location(place):
    if place == 'space':
        return 'in space'
    prep = 'on' if place in ('moon', 'beach', 'mountain', 'river') else 'in'
    return prep + ' the ' + place


def reserved(hero, place):
    # Exclude these combinations entirely. See evaluate.py.
    return (HERO.index(hero) + 3 * PLACES.index(place)) % 11 == 0


def sample(r, kind=None):
    choose = r.choice
    if kind is None:
        kind = r.choices(['explain', 'example', 'follow', 'chat', 'story', 'memory', 'unknown', 'sum'],
                         [31, 6, 14, 19, 12, 7, 7, 4])[0]
    prev = None
    if kind in ('explain', 'example', 'follow'):
        names, (answer, detail) = choose(TOPICS)
        topic = choose(names)
        q = choose(ASK).format(topic)
        a = answer
        if kind == 'follow':
            prev = (q, a)
            q = choose(FOLLOW)
            a = detail
        if kind == 'example':
            q, a = choose(DIRECT).format(topic), detail
    elif kind == 'chat':
        names, answers = choose(CHAT)
        q, a = choose(names), choose(answers)
    elif kind == 'story':
        hero, place = choose(HERO), choose(PLACES)
        while reserved(hero, place):
            hero, place = choose(HERO), choose(PLACES)
        q = choose(STORY)
        thing = article(hero) + hero
        setting = location(place)
        roll = r.random()
        if roll < .91:
            q += choose([' about ', ' about ', ' with ', ' of ']) + choose([thing, thing, hero])
        if roll < .7:
            q += ' ' + choose([setting, setting, 'in ' + place, 'on the ' + place])
        start, end = choose(ENDINGS)
        a = f"{thing.capitalize()} {setting} {start} {end}"
    elif kind == 'memory':
        if r.random() < .5:
            name = choose(NAMES)
            q = choose(['my name is ', 'hi my name is ', 'i am ', 'call me ', "i'm ", 'hello i am ']) + name
            a = 'Nice to meet you, ' + name + '!'
            nextq, reply = choose(NAME_Q), 'Your name is ' + name + '.'
        else:
            color = choose(COLORS)
            q = choose(['i like ', 'my favorite color is ', 'my favourite colour is ', 'i love ', 'my favourite color is ']) + color
            a = 'You like ' + color + '.'
            nextq, reply = choose(COLOR_Q), 'Your favorite color is ' + color + '.'
        if r.random() < .52:
            prev, q, a = (q, a), nextq, reply
    elif kind == 'sum':
        x, y = r.randrange(10), r.randrange(10)
        q = choose(['{} + {}', 'what is {} + {}', 'add {} and {}', '{} plus {}', 'what is {} plus {}', 'calculate {}+{}']).format(x, y)
        a = f'{x} + {y} = {x+y}.'
    elif kind == 'unknown':
        unknown = ' '.join(['~'] * r.randint(1, 6))
        q = choose(ASK + ('{}', '{}', '{}', 'who is {}', 'where is {}', 'can you {}', 'write {}',
                          'how to {}', 'tell me {}', 'give me {}', 'i want {}', 'i am {}',
                          'write code for {}', 'i want to learn {}', 'how can i {}', 'what is the capital of {}')).format(unknown)
        a = choose(UNSUPPORTED)
    else:
        raise ValueError(kind)
    return q, a, prev


def generate(n, seed):
    r = random.Random(seed)
    for _ in range(n):
        if CUSTOM and r.random() < min(.25, .02 + len(CUSTOM) / 400):
            yield r.choice(CUSTOM)
            continue
        q, a, prev = sample(r)
        if r.random() < .17:
            q = r.choice(PREFIX) + q
        if r.random() < .16:
            q += r.choice(SUFFIX)
        # Teach the model to handle topic changes after an unrelated exchange.
        if prev is None and r.random() < .34:
            pq, pa, _ = sample(r, r.choice(['explain', 'chat', 'chat', 'story', 'memory', 'sum']))
            prev = (pq, pa)
        yield q, a, prev


def lexicon():
    # Deterministic lexical inventory, independent of the length of a training run.
    for names, answers in TOPICS + CHAT:
        yield from product(names, answers)
    for q, a, prev in generate(12000, 382):
        yield q, a
        if prev:
            yield prev
    for q, a, prev in CUSTOM:
        yield q, a
        if prev:
            yield prev
