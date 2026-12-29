# Orbit model card

## Intended use

Orbit is a small offline experiment for learning how chat generation works. It can practice a few familiar topics, respond to an immediate follow-up and recombine elements of simple stories. It is unsuitable for important decisions, personal advice, factual research and general code generation. Check its answers.

## What is inside

| Component | Shipped value |
| --- | --- |
| Architecture | Decoder-only causal Transformer with a shared block |
| Trainable parameters | 564,992 |
| Depth | 3 fixed passes with learned pass embeddings |
| Model width | 128 |
| Attention | 4 heads, each 32 numbers wide, with rotary position encoding |
| Feed-forward layer | SwiGLU with hidden width 256 |
| Normalization | Pre-RMSNorm in both residual paths, final RMSNorm |
| Vocabulary | 1,564 entries including 5 control tokens |
| Position limit | 128 tokens, including control tokens and generated text |
| Chat context | One previous exchange when space permits |
| Number format | Float32 weights in both clients |
| Browser decoding | Per-pass KV cache, top-12 sampling, default temperature 0.45 |
| Python decoding | Full prefix recomputation for clarity |

The model has separate input and output embeddings. They contain 400,384 parameters together. The shared attention and feed-forward matrices contain 163,840. The remaining 768 are normalization gains and depth embeddings.

## How training was done

Training started with randomly initialized matrices, unit normalization gains and no imported model weights. The local corpus consists of short authored responses, alternate question forms and a generator that combines examples. It includes invented stories, names, colors and single-digit additions. The model sees earlier context and learns only the current reply and its end marker. There is no external model or answer retrieval at inference time.

| Stage | Seed | Updates | Batch size | Sampled examples | Reply tokens including end markers |
| --- | --- | --- | --- | --- | --- |
| Initial chat training | 42 | 5,200 | 14 | 72,800 | 1,297,487 |
| Additional chat practice | 107 | 1,850 | 12 | 22,200 | 412,335 |
| Total | | 7,050 | | 95,000 | 1,709,822 |

The total counts exposures, including repeats and paraphrases. The initial model had 1,438 tokens. Additional practice expanded its vocabulary while retaining the learned rows and columns. The second stage used a new optimizer state. There was no large-scale text pretraining, preference optimization, web search or human feedback loop. Training was performed on a CPU using Python 3.12 and NumPy 2.3.5. The two CSV logs record training metrics. Their token accuracy uses correct preceding tokens and does not measure how often Orbit answers a question correctly.

## Behavior of the included checkpoint

These checks generated complete replies with temperature zero. They use known concepts and highly structured prompts. They are development checks and do not estimate performance on general conversation. Sampling in the app can produce different results.

| Check | Passed | What was checked |
| --- | --- | --- |
| Reworded definitions | 85 / 85 | Exact match to a familiar explanation under a different question pattern |
| Follow-up examples | 84 / 85 | Exact match to the intended example using the preceding generated answer |
| Stories | 23 / 23 | Requested character and setting in the opening, with at least two periods and a final period |
| Name recall | 32 / 32 | Known name appears in the next reply |
| Addition | 100 / 100 | Exact expression and sum for two digits from 0 through 9 |

The data generator was replayed for both stages. The reworded definition and story prompts had zero normalized question matches in training. Story character and setting pairs were explicitly excluded from the generator. Individual characters, settings, plot fragments and teaching answers were familiar. Addition and name checks reuse the training domain. No claim about novel arithmetic follows from these scores.

The follow-up failure occurred after a question about gradients. Orbit gave a tokenization example instead. In a separate free-form check, it also answered a question about queue order with a conversational greeting. These examples show how a small model can confuse related words or reuse a whole sentence in the wrong context. See **checks/results.csv** and **checks/freeform.csv** for unedited outputs. The latter is qualitative and includes out-of-scope prompts.

## Engineering checks

- The ten Python tests cover numerical gradients, future-token masking, ignored padding, fitting a tiny batch, checkpoint loading, tokenization and training alignment.
- For one 42-token conversation, the cached JavaScript decoder and NumPy agreed on the generated reply. The maximum absolute difference across 65,688 compared logits was below 0.00002.
- A Node test ran the exported scripts with simulated elements and exercised generation, context, inspection, retry, reset, unknown tokens and Stop. Visual browser layout and physical device performance were not verified.

## Limitations and privacy

The English word-level tokenizer maps unfamiliar words to one unknown ID, so two unfamiliar names can become indistinguishable. Output is bounded to 48 predictions. The model can repeat itself, invent answers and miss parts of long questions. A high score in the inspector means a token is likely in context. It cannot establish whether an answer is true.

The standalone file embeds its vocabulary, model configuration and weights. The chat client makes no network requests. It has no history database or continuous learning. The training code is separate. If you share a custom model or an exported file, assume that training examples may be recoverable from its replies. Avoid adding secrets or sensitive information.
