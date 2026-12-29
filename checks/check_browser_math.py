"""Compare cached JS inference with NumPy on every token of an example conversation.
Requires Node 18+ only for this optional development check.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import numpy as np
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from export import WEB, bundle
from chat import Chat

model = Path(sys.argv[1]) if len(sys.argv)>1 else root/'orbit.npz'
bot = Chat(model)
q = 'Can you show me an example?'
prev = ('Explain a Transformer.', bot.generate('Explain a Transformer.'))
expected_prompt = bot.codec.prompt(q,prev,bot.model.c.context,48)
with tempfile.TemporaryDirectory() as tmp:
    script = Path(tmp) / 'compare.js'
    script.write_text((WEB/'engine.js').read_text(encoding='utf-8')+'\nconst e=createEngine('+bundle(model)+');\n'+
    'const q='+json.dumps(q)+', prev='+json.dumps(dict(q=prev[0],a=prev[1]))+';\n'+'''
const ids=e.prompt(q,prev);
const logits=ids.map((id,i)=>Array.from(e.step(id,i).logits));
const reply=Array.from(e.decode(q,prev)).at(-1).text;
process.stdout.write(JSON.stringify({ids,logits,reply}));''', encoding='utf-8')
    js=json.loads(subprocess.check_output(['node', str(script)]))
assert js['ids']==expected_prompt
ref=bot.model.logits(expected_prompt)
err=float(np.abs(np.array(js['logits'])-ref).max())
print(f"Compared {ref.size:,} scores across {len(expected_prompt)} positions. Max difference = {err:.8f}")
np.testing.assert_allclose(js['logits'],ref,rtol=1e-4,atol=1e-4)
assert js['reply']==bot.generate(q,prev)
print('Matching greedy replies:',js['reply'])
