import unittest
from language import Codec, pieces, render, vocabulary, SPECIAL, UNK, ASSISTANT, END
from train import batch_stream
from examples import reserved


class DataTests(unittest.TestCase):
    def setUp(self):
        self.codec = Codec(vocabulary([('Hello', 'Hello there!'), ('Give me an example.', 'Sure.')]))

    def test_word_and_punctuation_spacing(self):
        for s in ["I'm Orbit.", "I use 0.5.", "Try print('Hello') and sum([1, 2])."]:
            self.assertEqual(s, render(pieces(s)))

    def test_special_ids(self):
        self.assertEqual(self.codec.vocab[:5], SPECIAL)
        self.assertIn(UNK, self.codec.question('xxyyzz'))
        self.assertEqual(self.codec.question('HELLO!'), self.codec.question('hello'))
        self.assertEqual(self.codec.question('<assistant>').count(ASSISTANT), 1)

    def test_context(self):
        q = 'Give me an example.'
        last = ('Hello', 'Hello there!')
        self.assertEqual(self.codec.prompt(q,last,128,48), self.codec.turn(*last)+self.codec.question(q))
        self.assertEqual(self.codec.prompt(q,('Hello', 'Hello '*90),128,48), self.codec.question(q))
        self.assertEqual(len(self.codec.question('Hello '*80)), 40)

    def test_answer_position(self):
        def sample(n, seed):
            for _ in range(n):
                yield 'Hello', 'Hello there!', None
        ids, targets, weight = next(batch_stream(self.codec, 1, 2, 5, 128, sample))
        self.assertEqual(ids[0,2], ASSISTANT)
        self.assertEqual(targets[0,:2].tolist(), [-1,-1])
        self.assertEqual(targets[0,2:].tolist(), self.codec.encode('Hello there!')+[END])
        self.assertEqual(weight[0,2], 3)

    def test_held_out(self):
        self.assertTrue(reserved('robot', 'moon'))
        self.assertFalse(reserved('robot', 'garden'))


if __name__ == '__main__':
    unittest.main()
