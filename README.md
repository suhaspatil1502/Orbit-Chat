# Orbit

**[Open Orbit Chat →](https://suhaspatil1502.github.io/Orbit-Chat/)** · Runs in your browser. No sign-in or API key needed.

A small language model you can train, edit and chat with offline. It started with random weights and learned to predict the next token of a reply. The Python training code uses NumPy for arithmetic. The browser uses plain JavaScript. Neither client calls a service, loads another model or searches an answer database.

## Start chatting

1. [Try the live chat](https://suhaspatil1502.github.io/Orbit-Chat/) or open **Orbit-Chat.html** from a downloaded copy of this repository in Chrome, Edge or Firefox.
2. Ask **What is a looped Transformer?** Then ask **Give me an example.**
3. Click **Inspect tokens** below the answer. Step forward to see the model’s predictions at each position. The numbers under **Inside the loop** describe the size of the hidden vector. They are not a record of thoughts.
4. Ask **Write a story about a robot on the moon.** Increase the temperature in **Model lab** and click **Try again** for another version.

No Python, internet connection, server, GPU or API key is needed for the HTML file. Open the downloaded file in a browser if a preview only shows text or does not allow JavaScript. Enter sends a message and Shift+Enter adds a line. New chat clears this tab’s conversation. Refreshing the tab also clears it. The app does not save a chat log.

## Local files and privacy

Orbit needs no credentials or environment settings. Git ignores local `.env` files, the optional training file `data/extra.jsonl`, and extra checkpoints and HTML exports in the project root. Keep private experiments in separately named files. The included `orbit.npz` and `Orbit-Chat.html` are tracked and contain model weights. The browser can read everything shipped in an HTML file. Never put secrets in training text, JavaScript, or HTML.

## What to expect

Orbit practices English greetings, 85 short lessons with follow-up examples, a few simple programming questions, short stories, familiar names and sums of two single digits. It has a small vocabulary. It often repeats training sentences. It can also mix up facts, guess names or respond to the wrong part of a question. Keep questions short and ask one at a time. It cannot browse the internet, run code or reliably answer general questions.

The three passes are a design choice for this teaching model. Orbit makes no claim to reproduce any private model, its data, its hidden reasoning or its performance.

## Edit in VS Code on Windows

Open the project folder in VS Code. Use the integrated terminal from that folder. Python 3.10 or newer with NumPy is enough for training and terminal chat. These examples use the Windows Python launcher. On Linux or macOS, replace `py` with `python3`.

```powershell
py -m pip install -r requirements.txt
py chat.py
```

Installation may need internet access to fetch NumPy once. If NumPy is already installed, run the second command alone. Use `/new` to clear the previous turn, `/temp 0` to pick the most likely token, and `/quit` to exit.

| To change | Open |
| --- | --- |
| Lessons and follow-up examples | `data/topics.txt` |
| Short chats and extra conversation families | `data/chat.txt` and `data/practice.txt` |
| Custom messages | `data/extra.jsonl` |
| How examples and stories are generated | `examples.py` and `tune.py` |
| Word splitting and turn boundaries | `language.py` |
| Attention, the three passes, gradients or AdamW | `model.py` |
| Batching, masking and learning rate | `train.py` |
| Browser layout and controls | `web/page.html`, `web/style.css`, `web/ui.js` |
| Cached inference in the browser | `web/engine.js` |

After editing the interface, run `py export.py --out My-Chat.html`. That rebuilds the app using the included weights. Text or CSS edits do not require training. Editing the training data alone does not change a trained model.

## Teach Orbit something new

Create **data/extra.jsonl** locally and add lines using normal double quotes. Keep one JSON object per line. For a first experiment, try these three lines.

```jsonl
{"user":"What is a deque?","assistant":"A deque is a queue where you can add or remove items at either end."}
{"user":"Explain deque","assistant":"A deque is a queue where you can add or remove items at either end."}
{"previous":["What is a deque?","A deque is a queue where you can add or remove items at either end."],"user":"Give me an example","assistant":"Add 3 at the front and 8 at the back. You can remove either one first."}
```

Use English questions of at most 38 tokens and answers of at most 47 tokens. Punctuation counts separately in answers. Include multiple ways of asking each question. Use examples you are comfortable putting into the model, since a small model can memorize them.

```powershell
py tune.py --base orbit.npz --output my_model.npz --steps 900
py chat.py --model my_model.npz --temperature 0 --ask "What is a deque?"
py export.py --model my_model.npz --out My-Chat.html
```

Tuning keeps the existing token IDs and adds new words. It mixes your examples with general practice. Try an unseen phrasing and retest older topics too. More examples may be needed. You can always return to **orbit.npz**.

## Rebuild from zero

Start with the files as shipped, with **data/extra.jsonl** absent or empty. Each run writes its own model and a CSV log. The first command creates every weight from scratch. The second continues training that same model with broader examples and a larger vocabulary.

```powershell
py train.py --output base.npz
py tune.py --base base.npz --output rebuilt.npz
py export.py --model rebuilt.npz --out Rebuilt-Chat.html
py chat.py --model rebuilt.npz --ask "What is attention?" --temperature 0
```

To see the pipeline work quickly on a low-memory laptop, try `py train.py --batch 4 --steps 30 --output test.npz`. Thirty steps produce a test checkpoint with mostly incoherent text. Use the full run to learn the conversations. Reducing batch size lowers memory use and reduces the number of examples processed at a given step count. Training time and exact learned weights vary by CPU and numerical library.

## How the model works

1. **Tokenizer.** The question becomes lowercase word IDs with punctuation normalized. Unrecognized pieces share an unknown ID. The response vocabulary keeps capitalization. The model receives user, assistant and end markers.
2. **Context.** The clients keep up to one previous exchange if it fits, plus the last 38 pieces of the new question. The context window is 128 tokens. The decoder reserves 48 positions for generation including its end marker.
3. **Attention.** Each 128-number embedding enters a shared block. RMS normalization, four attention heads, rotary positions and a causal mask let the current position use earlier tokens. Residual connections add the new information to the existing state.
4. **Depth.** A gated SwiGLU feed-forward network transforms that state. The same block is applied three times with different learned pass embeddings. The loop reuses parameters. The browser keeps a separate key/value cache for each pass.
5. **Generation.** A final normalization and projection produce one score per vocabulary item. The decoder masks control tokens except the end marker. Temperature zero picks the highest score. Positive temperatures sample from the top 12. The inspector shows the top four probabilities before temperature scaling and truncation.
6. **Learning.** During training the model sees the correct earlier tokens. Cross-entropy is evaluated on the current assistant reply and end marker. The first reply prediction receives triple weight. Gradients flow backward through all three passes and accumulate on the same block weights. AdamW updates them with gradient clipping, warmup and cosine decay.

There are two distinct loops. The inner loop refines the hidden representation three times. The outer loop appends a generated token and continues until the end marker or token limit. Chatting changes the context only. Training changes the weights.

## Verify the build

```powershell
py -m unittest -v
py evaluate.py
py checks/freeform.py
```

The first command checks numerical derivatives, causal masking, padding, our small fitting test, checkpoint round trips and the tokenizer. The next two write fresh results in the current folder. The original measurements and generated replies are in **checks/**. See **MODEL_CARD.md** for interpretation.

Two optional checks require Node.js 18 or newer. The first compares JavaScript scores with the NumPy reference. The second exercises the exported chat controller with simulated UI elements. Only run that test on an HTML export you trust.

```powershell
py checks/check_browser_math.py
node checks/test_export.cjs Orbit-Chat.html
```

## Further reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) introduces the Transformer.
- [Universal Transformers](https://arxiv.org/abs/1807.03819) explores recurrent self-attention.
- [Scaling up Test-Time Compute with Latent Reasoning](https://arxiv.org/abs/2502.05171) studies recurrent depth at a much larger scale.
