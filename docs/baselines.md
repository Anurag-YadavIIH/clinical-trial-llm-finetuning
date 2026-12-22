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

## Results on validation

Qwen3-1.7B on 464 validation documents with crowd labels, run on a Kaggle T4 on 23 December 2026. Brackets are 95% bootstrap
intervals. All numbers: `docs/baselines_val.json`. These are not test results.

| Metric | Zero-shot | Few-shot (baseline) | Few-shot, second examples |
| --- | --- | --- | --- |
| JSON valid | 0.998 [0.994, 1.000] | 0.989 [0.978, 0.998] | 0.998 [0.994, 1.000] |
| Mean field F1 | 0.463 [0.442, 0.484] | 0.475 [0.450, 0.502] | 0.424 [0.403, 0.446] |
| Mean unique-token F1 | 0.528 [0.506, 0.550] | 0.525 [0.498, 0.551] | 0.482 [0.460, 0.506] |
| Population F1 | 0.546 [0.526, 0.567] | 0.581 [0.560, 0.600] | 0.557 [0.537, 0.576] |
| Intervention F1 | 0.467 [0.443, 0.491] | 0.497 [0.472, 0.520] | 0.391 [0.367, 0.414] |
| Control F1 | 0.307 [0.229, 0.386] | 0.298 [0.203, 0.396] | 0.233 [0.159, 0.308] |
| Outcomes F1 | 0.531 [0.511, 0.551] | 0.525 [0.506, 0.546] | 0.515 [0.496, 0.535] |
| Control left empty | 0.826 [0.786, 0.865] | 0.913 [0.882, 0.942] | 0.919 [0.890, 0.945] |
| Control missed | 0.546 [0.460, 0.633] | 0.585 [0.500, 0.670] | 0.677 [0.594, 0.758] |
| Sample size accuracy | 0.866 [0.826, 0.905] | 0.870 [0.830, 0.909] | 0.878 [0.838, 0.917] |
| Hallucinated values | 0.126 [0.113, 0.138] | 0.157 [0.144, 0.170] | 0.138 [0.122, 0.155] |

| Paired difference | Mean field F1 | Mean unique-token F1 |
| --- | --- | --- |
| Few-shot minus zero-shot | +0.012 [-0.013, +0.039] | -0.004 [-0.030, +0.023] |
| Few-shot minus second examples | +0.051 [+0.030, +0.076] | +0.042 [+0.020, +0.067] |

Outputs that hit the token limit: 1 zero-shot, 3 few-shot, 0 with the second examples. No run ran out of memory.
The file of the second set shows this for every document (batch size 8 throughout). For the first two runs the evidence is the
Kaggle log: no out-of-memory message, and 29 and 58 batches, which is exactly 464 / 16 and 464 / 8.

**What this shows**

1. **The worked examples did not clearly help.** The headline difference between few-shot and zero-shot includes 0. The
   examples made the model invent a control less often (-0.090 [-0.128, -0.051]) and raised population and intervention
   F1 a little, but not the average over the four fields. The two gains are mostly annotation style: on unique-token F1
   they are +0.014 [-0.008, +0.034] and +0.002 [-0.015, +0.019]. The examples also made hallucination worse: +0.031
   [+0.015, +0.046] over all values, and for population from 0.219 to 0.356 (+0.137 [+0.097, +0.177]).
2. **The choice of examples matters.** The second set scores lower, and that interval excludes 0. A few-shot score
   therefore describes one prompt, not what this model can do at best.
3. **The model copies from the examples.** With the first set, 101 values in 54 of 464 documents are missing from the
   document's own abstract but stand in the abstract of an example. The most common one, 40 of the 101, is a phrase about
   "patients with arteriographically proven coronary artery disease". With the second set it is 170 values in 34
   documents. This is not coincidence: the zero-shot run, which never saw the examples, has 1 such value for the first
   set and 0 for the second. Most other values that were not found use only words of the abstract, but not as one
   phrase. Numbers: `scripts/check_copying.py`.
4. **Control is the weakest field.** It looks good when it should be empty and misses more than half of the real controls.

**Rule added after seeing these results, before any training.** Because there is no clear difference between
zero-shot and few-shot here (the interval still allows a few-shot gain of up to 0.039), fine-tuning must beat **both**
on the test set, each with a paired interval above 0. This is stricter than rule 4. The prompt and the examples are not
changed.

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
