# Baselines: what fine-tuning has to beat

Phase 3 of the project. The systems, the prompt and the first example set were fixed before any model was run.
Later additions are marked as such.

## Systems

| System | Role |
| --- | --- |
| Qwen3-1.7B, zero-shot | instructions only |
| **Qwen3-1.7B, few-shot** | **main baseline**: instructions and three worked examples |
| gpt-oss-120b, few-shot | larger hosted model, for scale |
| Crowd labels | human reference on the test set, see [evaluation.md](evaluation.md) |

**Why Qwen3-1.7B.** Apache 2.0 licence, text only, and small enough for training on a free T4 and for running on
a 4 GB laptop GPU. The newer Qwen3.5-2B was considered and not used: it is an image and text model with a
hybrid attention design, which adds parts this task does not need and more that can break in training and export.
The revision is pinned to commit `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.

**Why gpt-oss-120b.** It has a free plan on Groq and open weights, so the comparison does not depend on a closed
model.

## Prompt

All systems get the same instructions (`SYSTEM` in `src/pico_extract/baselines/prompts.py`). They state the
labelling convention: copy every distinct mention word for word. The fine-tuned model of phase 4 will be trained
and tested on the zero-shot prompt.

| Prompt | Hash |
| --- | --- |
| zero-shot | `ce013ecae631b7db` |
| few-shot | `956a364343068875` |

**Worked examples.** Three training documents, chosen by a rule in code (`choose_examples`), not by hand: two
without a control and one with. PMIDs: `splits/fewshot_pmids.txt`.

The first version of the rule asked only for a sample size, filled fields and a typical length. Its picks included a
study of a rating scale and an abstract that mentions placebo without a control label. Such examples contradict the
instructions and would weaken the baseline, which would flatter fine-tuning. The rule was therefore extended,
before any model was run, with three checks that the labels follow the instructions. 381 training documents pass
these checks.

**The checks are not perfect.** The labels come from the crowd, and a simple rule cannot see everything. In the chosen
set, 384024 lists a sentence about doses as population; 11824175 lists 3 children from an earlier report; 2486557 is a
trial protocol, so its sample size of 1,000 is planned, and it lists a diagnostic test as an intervention. Replacing them
by hand would swap a rule for an opinion, so they stay.

**Second example set (added after the first run had started, before any score was seen).** To measure how much the
few-shot score depends on the three examples, the next three documents by the same rule are run on validation only
(`splits/fewshot_set2_pmids.txt`, prompt hash `f6632cfbfa63f614`). They are noisy too: 11714591 is an
observational study and lists "abstinence" as both intervention and outcome. Similar scores would therefore show that
the result is stable across two noisy sets, not that cleaner examples could not do better. Set 1 stays the baseline
whatever the result; set 2 is never run on the test set and is not used to pick the better one.

## Generation

| Setting | Qwen3-1.7B | gpt-oss-120b |
| --- | --- | --- |
| Decoding | greedy, thinking off | temperature 0, low reasoning effort |
| Limit | 1,024 new tokens | 3,000 tokens including hidden reasoning |
| Precision | float16 | chosen by the provider |

- No constrained decoding and no repair: valid JSON is part of the task.
- The Qwen3 model card suggests sampling instead of greedy decoding because of possible repetition. Greedy removes the
  randomness of sampling, but a rerun is not guaranteed to be identical: batch size and padding can change float16
  results slightly. The number of outputs that hit the token limit is reported with the results.
- Batch size is 16 for zero-shot and 8 for few-shot, and is halved if the GPU runs out of memory. Runs made with the
  current script store it for every document. The first two runs were made with an earlier copy that did not; their logs
  show whether it was halved.
- transformers is pinned to 5.20.2 in the notebook, the version Kaggle had for the first runs.
- A hosted model can change without notice, so the time of every answer and the served model name are stored.

## Rules

1. Validation is used to find technical faults, such as a wrong chat template. If the prompt changes, the change and
   its reason are written here, and every system is run again.
2. The hosted model is tried on 5 validation documents only, because the free plan is small. It is scored on the
   test set and is not used to choose anything.
3. The test set is run once, after the validation runs are accepted.
4. "Fine-tuning helps" requires beating the few-shot row on mean field F1, with a paired interval above 0. Mean
   unique-token F1 decides how that is described, by the reading table in [evaluation.md](evaluation.md): if only the
   headline improves, the gain is reported as mostly annotation style.

## Results

Not run yet. The generation script was only checked for technical faults on 3 validation documents on a CPU:
all outputs were valid JSON and stopped on their own, and an interrupted run resumed. No score was computed and
nothing was changed because of it.

## Commands

```bash
uv run python scripts/build_prompts.py
# on a GPU, see notebooks/phase3_baselines.ipynb
python generate_hf.py --prompts val_few_shot.jsonl --out qwen_val_few_shot.jsonl --batch-size 8
# hosted model, needs GROQ_API_KEY in .env
uv run python scripts/run_groq.py --prompts outputs/phase3/prompts/val_few_shot.jsonl \
    --out outputs/phase3/hosted_val_few_shot.jsonl --limit 5
uv run python scripts/evaluate.py outputs/phase3/qwen_val_few_shot.jsonl \
    --compare outputs/phase3/qwen_val_zero_shot.jsonl --out outputs/phase3/val_report.json
```
