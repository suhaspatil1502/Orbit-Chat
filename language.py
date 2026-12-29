"""Tokenizer and chat format, shared by training, evaluation and the CLI."""
import re

SPECIAL = ['<pad>', '<unk>', '<user>', '<assistant>', '<end>']
PAD, UNK, USER, ASSISTANT, END = range(5)
PIECE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*|[0-9]+(?:\.[0-9]+)?|[^\sA-Za-z0-9]")


def pieces(text, user=False):
    text = text.replace("’", "'").replace("‘", "'")
    if user:
        text = re.sub(r'[.,!?"()\-:;]+', ' ', text.lower())
    return PIECE.findall(text)


def render(tokens):
    s = ' '.join(tokens)
    s = re.sub(r" +([.,?!:;)\]])", r"\1", s)
    s = re.sub(r"\b(sum|print) \(", r"\1(", s)
    s = re.sub(r"' ([A-Za-z]+) '", r"'\1'", s)
    return re.sub(r"([(\[]) +", r"\1", s)


def vocabulary(texts):
    found = set()
    for question, answer in texts:
        found.update(pieces(question, True))
        found.update(pieces(answer))
    found.discard('~')  # Unknown-word augmentation during training
    return SPECIAL + sorted(found - set(SPECIAL))


class Codec:
    def __init__(self, vocab):
        self.vocab = vocab
        self.ids = {value: i for i, value in enumerate(vocab)}
        if vocab[:len(SPECIAL)] != SPECIAL:
            raise ValueError("Unexpected vocabulary")

    def encode(self, text, user=False):
        return [self.ids.get(t, UNK) for t in pieces(text, user)]

    def question(self, text):
        return [USER] + (self.encode(text, True)[-38:] or [UNK]) + [ASSISTANT]

    def turn(self, question, answer):
        return self.question(question) + self.encode(answer) + [END]

    def prompt(self, question, last, context, reserve):
        current = self.question(question)
        if len(current) + reserve > context:
            raise ValueError("Prompt plus reply limit exceeds the context")
        if last:
            prev = self.turn(*last)
            if len(prev) + len(current) + reserve <= context:
                return prev + current
        return current
