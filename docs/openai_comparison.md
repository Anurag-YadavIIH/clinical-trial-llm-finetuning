# Comparison with an OpenAI model: plan

Written on 27 December 2026, before any OpenAI model was called. **Status: prepared, not run.** It costs money, so it runs only
after the price for the chosen model has been approved.

## Question

How does the fine-tuned Qwen3-1.7B compare with a paid OpenAI model that gets the same few-shot prompt?

This is an extra, for scale. **It decides nothing about the final test**: that result is fixed (see
[final_test.md](final_test.md)), and no prompt, epoch or setting of this project changes because of it.

## Setup

| Part | Choice |
| --- | --- |
| Documents | the 464 validation documents, with crowd labels. The test set is not used, and the script refuses it |
| Prompt | few-shot, hash `956a364343068875`, the same as for Qwen3 and gpt-oss-120b |
| Schema and scorer | unchanged, no repair of invalid answers, no JSON mode |
| Decoding | low reasoning effort, as for gpt-oss-120b; no temperature setting; at most 3,000 tokens including hidden reasoning |
| Model | `gpt-6-luna`, the cheapest current OpenAI text model: $0.10 per million input tokens, $0.50 output (27 December 2026) |

The script is first tried on 5 documents, only to find technical faults and to project the cost. The other documents follow only
if the projection is under the limit. The prompt is not tuned for the OpenAI model.

## What is reported

- **Main number:** mean field F1, as the paired difference fine-tuned minus OpenAI with a 95% bootstrap interval over
  documents. An interval that includes 0 is reported as no clear difference.
- **Also:** mean unique-token F1, each field, valid JSON, hallucinated values, tokens and cost.
- The result is reported whichever system scores higher.

## Limits known before the run

- The fine-tuned model has an advantage here: it learned the crowd's labelling style, and its epoch was chosen on these same
  validation documents. The OpenAI model sees three examples. A lower score is therefore not proof that it understands
  the abstracts less well.
- One prompt and one run describe that prompt, not the best the model can do.
- The abstracts are public PubMed records and may be in the training data of either model.
- A hosted model can change without notice, so the served model name and the time of every answer are stored.

## Size

Estimated on 27 December 2026 for 464 documents: about **880,000 input tokens** and **120,000 output tokens**. Input is the count
of the Qwen tokenizer, scaled by the ratio seen with gpt-oss-120b (0.999). Output is the average of gpt-oss-120b on
other documents of the project (255 tokens, low reasoning effort). A model that reasons more can use several times as much.

## Spending limit

`--max-usd` is required. Before every request the script adds the highest price that request could have to what was already
spent, and stops if the sum is over the limit. Requests that broke off without an answer are counted at their highest price,
because they may have been charged. The limit for this comparison is **$1.00**, all runs together. The input price is given as
$0.125, the rate for writing to the cache, so that the count can only be too high. Expected cost: about $0.15 to $0.20. The amounts are computed from the prices given on the command line, so those
must be right; the OpenAI dashboard is the reference.

## Commands

```bash
# needs OPENAI_API_KEY in .env; prices in US dollars per million tokens
uv run python scripts/run_openai.py --model gpt-6-luna --reasoning-effort low --no-temperature \
    --input-price 0.125 --output-price 0.50 --max-usd 1.00 \
    --prompts outputs/phase3/prompts/val_few_shot.jsonl --out outputs/openai/val_few_shot.jsonl --limit 5
# the same command without --limit continues with the rest
```
