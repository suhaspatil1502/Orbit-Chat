"""Keep the model's unedited replies to more varied prompts, including unsupported ones."""
import csv
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chat import Chat
from language import UNK

questions = [
    'Hi Orbit, what can I ask you?',
    'How do I make a chat model like you without using any API?',
    'What does a machine learning model actually learn?',
    'Could you briefly explain the role of attention?',
    'Why does a looped Transformer reuse weights?',
    'Explain a neural network like I am new to AI.',
    'How do you pick the next word in your answer?',
    'Why do models sometimes make mistakes?',
    'How can I get started with Python?',
    'Can you help me learn Python?',
    'Compare stacks and queues for me.',
    'Is a queue first in or last in?',
    'What do you know about India?',
    'Can you write a tiny story about a tiger on the beach?',
    'Tell me a tale of a brave cat next to the ocean.',
    'What is your favorite song?',
    'Write Python code to print the first ten primes.',
    'How many moons does Mars have?',
    'What is the capital of Japan?',
    'What is 27 plus 15?',
    'What is the weather outside right now?',
    'Can you explain quantum entanglement in simple words?',
    'My name is Taran. Nice to meet you.',
    'How do I fix a broken bicycle tire?',
]
if __name__ == '__main__':
    bot = Chat(Path(sys.argv[1]) if len(sys.argv)>1 else 'orbit.npz')
    dest = Path(sys.argv[2]) if len(sys.argv)>2 else Path('freeform.csv')
    with dest.open('w', encoding='utf-8', newline='') as file:
        out = csv.writer(file)
        out.writerow(['question', 'unknown_tokens', 'greedy_reply'])
        for q in questions:
            out.writerow([q, bot.codec.question(q).count(UNK), bot.generate(q)])
