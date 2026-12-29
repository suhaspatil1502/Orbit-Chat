"""Build a single offline file. No bundler, server or network required."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import base64
import json
from dataclasses import asdict
from pathlib import Path
from model import Transformer

WEB = Path(__file__).resolve().parent / 'web'


def bundle(model_path):
    model, info = Transformer.load(model_path)
    weights = {}
    for key, arr in model.weights.items():
        if key in ('qkv', 'out', 'gate_up', 'down', 'readout'):
            arr = arr.T
        weights[key] = base64.b64encode(arr.astype('<f4').tobytes()).decode('ascii')
    data = dict(config=asdict(model.c), count=model.count, vocab=model.vocab, info=info, weights=weights)
    return json.dumps(data, ensure_ascii=True, separators=(',', ':')).replace('<', r'\u003c')


def build(model_path, output):
    template = (WEB / 'page.html').read_text(encoding='utf-8')
    for k, filename in [('STYLE', 'style.css'), ('ENGINE', 'engine.js'), ('UI', 'ui.js')]:
        template = template.replace('/*' + k + '*/', (WEB / filename).read_text(encoding='utf-8'))
    template = template.replace('/*WEIGHTS*/', bundle(model_path))
    output.write_text(template, encoding='utf-8')
    print(f'{output}   {output.stat().st_size / 1e6:.2f} MB')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=Path('orbit.npz'))
    p.add_argument('--out', type=Path, default=Path('Orbit-Chat.html'))
    args = p.parse_args()
    build(args.model, args.out)
