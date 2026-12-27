# Comparison with an OpenAI model

Written on 27 December 2026, before any OpenAI model was called. The results were added after the run.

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

## Size, estimated before the run

Estimated on 27 December 2026 for 464 documents: about **880,000 input tokens** and **120,000 output tokens**. Input is the count
of the Qwen tokenizer, scaled by the ratio seen with gpt-oss-120b (0.999). Output is the average of gpt-oss-120b on
other documents of the project (255 tokens, low reasoning effort). A model that reasons more can use several times as much.

## Spending limit

`--max-usd` is required. Before every request the script adds the highest price that request could have to what was already
spent, and stops if the sum is over the limit. Requests that broke off without an answer are counted at their highest price,
because they may have been charged. The limit for this comparison is **$1.00**, all runs together. The input price is given as
$0.125, the rate for writing to the cache, so that the count can only be too high. Expected cost: about $0.15 to $0.20. The amounts are computed from the prices given on the command line, so those
must be right; the OpenAI dashboard is the reference.

## Results

Run on 27 December 2026: all 464 validation documents, one answer each. Brackets are 95% bootstrap intervals. All numbers:
`docs/openai_val.json`. These are validation results, not test results.

| Metric | Qwen3-1.7B, few-shot | gpt-6-luna, few-shot | Fine-tuned Qwen3-1.7B | Fine-tuned minus gpt-6-luna |
| --- | --- | --- | --- | --- |
| **Mean field F1** | 0.475 [0.450, 0.502] | 0.562 [0.545, 0.581] | 0.619 [0.597, 0.642] | +0.057 [+0.028, +0.084] |
| Mean unique-token F1 | 0.525 [0.498, 0.551] | 0.593 [0.575, 0.612] | 0.637 [0.614, 0.661] | +0.044 [+0.015, +0.073] |
| Population F1 | 0.581 [0.560, 0.600] | 0.682 [0.663, 0.700] | 0.759 [0.741, 0.777] | +0.078 [+0.058, +0.099] |
| Intervention F1 | 0.497 [0.472, 0.520] | 0.557 [0.534, 0.579] | 0.627 [0.602, 0.652] | +0.070 [+0.047, +0.094] |
| Control F1 | 0.298 [0.203, 0.396] | 0.343 [0.285, 0.404] | 0.372 [0.294, 0.456] | +0.029 [-0.076, +0.128] |
| Outcomes F1 | 0.525 [0.506, 0.546] | 0.667 [0.650, 0.686] | 0.718 [0.698, 0.736] | +0.050 [+0.036, +0.065] |
| Control missed | 0.585 [0.500, 0.670] | 0.092 [0.044, 0.144] | 0.423 [0.338, 0.507] | +0.331 [+0.256, +0.412] |
| Control invented | 0.081 [0.053, 0.113] | 0.353 [0.302, 0.404] | 0.120 [0.086, 0.155] | -0.234 [-0.281, -0.190] |
| Sample size accuracy | 0.870 [0.830, 0.909] | 0.840 [0.795, 0.882] | 0.973 [0.951, 0.992] | +0.134 [+0.091, +0.178] |
| Hallucinated values | 0.157 [0.144, 0.170] | 0.005 [0.003, 0.006] | 0.004 [0.002, 0.006] | -0.001 [-0.003, +0.002] |
| JSON valid | 0.989 [0.978, 0.998] | 0.996 [0.989, 1.000] | 1.000 [1.000, 1.000] | +0.004 [+0.000, +0.011] |

gpt-6-luna minus few-shot Qwen3-1.7B, mean field F1: +0.087 [+0.063, +0.113].

**Tokens and cost.** 849,020 input and 181,439 output tokens, of which 101,003 were hidden reasoning. The cost was **$0.20**, computed
from the saved usage and the listed prices. No request was lost.

**What this shows**

1. **The fine-tuned model scores higher on this task and this labelling style.** The interval of the difference is above 0, also on
   unique-token F1. The limits listed above apply: it learned this style, and its epoch was chosen on these documents, so
   part or all of the gap may be that advantage.
2. **Control is a trade-off, with no clear difference in F1.** gpt-6-luna misses far fewer real controls, but it names one much more
   often where the labels have none.
3. **Both rarely invent text.** The hallucination rates do not clearly differ.
4. **Two of the 464 answers of gpt-6-luna were invalid:** one did not match the schema, and one was not valid JSON. One answer in
   the run stopped at the 3,000 token limit.

## Commands

```bash
# needs OPENAI_API_KEY in .env; prices in US dollars per million tokens
uv run python scripts/run_openai.py --model gpt-6-luna --reasoning-effort low --no-temperature \
    --input-price 0.125 --output-price 0.50 --max-usd 1.00 \
    --prompts outputs/phase3/prompts/val_few_shot.jsonl --out outputs/openai/val_few_shot.jsonl --limit 5
# the same command without --limit continues with the rest
```
