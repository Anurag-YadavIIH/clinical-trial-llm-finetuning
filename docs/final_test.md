# Final test plan

Written on 24 December 2026, before any system was run on the test set and before any prompt was built from it. The
results will be added below the plan, and the plan itself will not be edited after that.

**Question.** Does fine-tuning Qwen3-1.7B help, compared with prompting the same model, on 183 abstracts
labelled by medical experts?

Most of this was already fixed in [evaluation.md](evaluation.md), [baselines.md](baselines.md) and
[training.md](training.md). This page puts it in one place. Points marked **new** were not written down before.

## Systems

| System | Prompt (hash) | Batch size | Role |
| --- | --- | --- | --- |
| **Fine-tuned**: checkpoint 496 (epoch 2), merged into the float16 base model | zero-shot (`ce013ecae631b7db`) | 16 | the model being tested |
| **Few-shot**: Qwen3-1.7B | few-shot, example set 1 (`956a364343068875`) | 8 | main baseline |
| **Zero-shot**: Qwen3-1.7B | zero-shot (`ce013ecae631b7db`) | 16 | second baseline |
| **Hosted**: `openai/gpt-oss-120b` on Groq | few-shot, example set 1 (`956a364343068875`) | one at a time | for scale, does not decide |
| **Crowd labels** of the same 183 documents | none | none | human reference, does not decide |

Epochs 1 and 3 and the second example set are not run on the test set.

## Settings

The same as on validation.

| Setting | Qwen3-1.7B, all three systems | gpt-oss-120b |
| --- | --- | --- |
| Decoding | greedy, thinking off | temperature 0, low reasoning effort |
| Limit | 1,024 new tokens | 3,000 tokens including hidden reasoning |
| Precision | float16 | chosen by the provider |
| Version | base revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, transformers 5.20.2, peft 0.22.0 for merging | served model name and time are saved with every answer |

- Qwen3-1.7B runs on one Kaggle T4. The batch size is halved only if the GPU runs out of memory, and is saved per document.
- No constrained decoding and no repair. An invalid or cut-off output is a failure.

## Metrics

Definitions are in [evaluation.md](evaluation.md) and do not change. Every metric gets a 95% interval from 2,000 bootstrap
resamples of the documents (seed 0). Comparisons are paired: both systems are scored on the same drawn documents.

- **Headline:** mean field F1.
- **Second:** mean unique-token F1, which decides the wording if the headline passes.
- **Reported for every system:** valid JSON, the F1 of each field, control left empty and control missed, sample size
  accuracy, **expert null kept**, hallucinated values, and the number of outputs that hit the token limit.

**Expert null kept** is the share of documents without a sample size in the expert targets where the system also answers
`null`. Phase 1 counted 146 documents with a value, so it rests on 37 documents. It is the only check of a known
risk: the fine-tuned model gave a number in 154 of the 202 validation documents with a null crowd label. It is
reported next to sample size accuracy, whatever it shows. It is not exact, because the experts missed some numbers too, and
because a target is also `null` where only group sizes and no clear total are given.

## Main comparison and success

**Main comparison:** fine-tuned minus few-shot, in mean field F1, with its paired 95% interval.

**Fine-tuning counts as a success only if** this interval lies above 0 **and** the interval of fine-tuned minus zero-shot also
lies above 0. The second condition was added after the validation baselines and before training, because few-shot was not
clearly better than zero-shot.

| Fine-tuned minus few-shot | Fine-tuned minus zero-shot | Conclusion |
| --- | --- | --- |
| above 0 | above 0 | fine-tuning helps |
| only one of the two above 0 | | not shown, reported with both numbers |
| neither above 0 | | fine-tuning did not help, reported plainly |

If it passes, mean unique-token F1 is read for each comparison:

- its interval is also above 0: the model finds more of the right content;
- it is not: the gain is mostly annotation style, and is reported that way.

No other metric can turn a failure into a success. With 39 metrics, some will exclude 0 by luck.

**What the test can detect (new).** On validation the interval of the main comparison is about 0.034 wide on each side. Scaled
to 183 documents, that is about 0.054. A real gain smaller than that may not show. The estimate of 0.04 in
[training.md](training.md) came from few-shot minus zero-shot, whose interval is narrower.

## Rules for the run

1. The test set is used once, for all systems. The answers may be generated in several sessions, because the free Groq plan
   needs two to three days, but **nothing is scored until all of them are complete (new)**.
2. Before scoring, only technical points are checked: 183 documents, each exactly once, the right prompts and settings,
   and the number of outputs that hit the token limit.
3. **A system is run again only for a technical fault (new)**: a crash, missing documents or wrong settings. This is decided
   before scoring and written down here. A weak or badly formatted answer is not a fault.
4. If the hosted model cannot be finished, for example because Groq withdraws it, its row says so and the others are scored
   without it **(new)**. It does not decide anything.
5. No prompt, setting, checkpoint or metric changes after the test scores are seen.
6. The result is reported whatever it is.
7. Running Groq on the test set, making the crowd reference and scoring each need Anurag's approval first.

## Phase 5 will not change this result

Phase 5 compares LoRA ranks and training-set sizes **on validation only**. None of its models is run on the test set, and the
test scores are not used to choose anything in it. If phase 5 finds a better setting, it is reported as a
validation finding next to this result and does not replace it.

## Limits known in advance

- The model learned from crowd labels and is tested against expert labels. The gain may be smaller than on validation.
- Validation and test scores cannot be compared directly, because the labels come from different people.
- Phase 1 used the test labels to decide which fields to keep, and 40 test abstracts were read to check the sample sizes
  ([data.md](data.md)). No prompt, setting or checkpoint was chosen with them.
- One training run with one seed: the intervals do not cover how much another run would differ.
- The abstracts are from 1965 to 2016 and EBM-NLP has been public since 2018, so any of the models may have seen them before.

## Commands

```bash
# prompts for the test documents, without their labels
uv run python scripts/build_prompts.py --split test --allow-test --out-dir outputs/final_test/kaggle_upload
# the three Qwen systems run in a notebook on Kaggle; the hosted model runs on the laptop
uv run python scripts/run_groq.py --prompts outputs/final_test/kaggle_upload/test_few_shot.jsonl \
    --out outputs/final_test/hosted_test_few_shot.jsonl
uv run python scripts/crowd_reference.py --allow-test --out outputs/final_test/crowd_test.jsonl
# main comparison; repeated with qwen_test_zero_shot.jsonl, hosted_test_few_shot.jsonl and crowd_test.jsonl
uv run python scripts/evaluate.py outputs/final_test/tuned_test.jsonl --split test --allow-test \
    --compare outputs/final_test/qwen_test_few_shot.jsonl --out outputs/final_test/tuned_vs_few_shot.json
```

## Results

Scored once, on 25 December 2026, after all systems were complete. 183 documents, 95% intervals in brackets.

**Conclusion by the plan's table: fine-tuning helps.** Both deciding intervals lie above 0.

| Fine-tuned minus | Mean field F1 | Mean unique-token F1 | Role |
| --- | --- | --- | --- |
| **few-shot** | +0.124 [+0.083, +0.162] | +0.088 [+0.047, +0.129] | decides (main comparison) |
| **zero-shot** | +0.131 [+0.087, +0.181] | +0.079 [+0.034, +0.132] | decides (second condition) |
| hosted gpt-oss-120b | +0.097 [+0.056, +0.139] | +0.051 [+0.010, +0.095] | does not decide |
| crowd labels | -0.105 [-0.144, -0.063] | -0.093 [-0.134, -0.050] | does not decide |

All metrics and counts: [final_test.json](final_test.json).

Mean unique-token F1 is also above 0 in both deciding comparisons, so by the plan's wording rule the model finds more of the
right content, and the gain is not mostly annotation style.

| System | Mean field F1 | Mean unique-token F1 |
| --- | --- | --- |
| Fine-tuned | 0.602 [0.572, 0.633] | 0.622 [0.590, 0.655] |
| Few-shot | 0.478 [0.443, 0.515] | 0.534 [0.496, 0.571] |
| Zero-shot | 0.471 [0.436, 0.502] | 0.543 [0.505, 0.575] |
| Hosted (gpt-oss-120b) | 0.505 [0.476, 0.534] | 0.571 [0.541, 0.601] |
| Crowd labels | 0.707 [0.675, 0.734] | 0.715 [0.685, 0.742] |

### Fields and other measures

| F1 of each field | Fine-tuned | Few-shot | Zero-shot | Hosted (gpt-oss-120b) | Crowd labels |
| --- | --- | --- | --- | --- | --- |
| Population | 0.776 | 0.594 | 0.538 | 0.660 | 0.751 |
| Intervention | 0.526 | 0.455 | 0.428 | 0.457 | 0.624 |
| Control | 0.398 | 0.376 | 0.434 | 0.336 | 0.698 |
| Outcomes | 0.709 | 0.489 | 0.483 | 0.565 | 0.756 |

| Fine-tuned minus, F1 | Few-shot | Zero-shot | Hosted |
| --- | --- | --- | --- |
| Population | +0.183 [+0.147, +0.220] | +0.238 [+0.194, +0.279] | +0.116 [+0.077, +0.152] |
| Intervention | +0.071 [+0.034, +0.109] | +0.098 [+0.054, +0.141] | +0.069 [+0.026, +0.112] |
| Control | +0.022 [-0.121, +0.162] | -0.036 [-0.204, +0.150] | +0.062 [-0.088, +0.214] |
| Outcomes | +0.220 [+0.190, +0.249] | +0.226 [+0.198, +0.253] | +0.143 [+0.116, +0.173] |

| Measure | Fine-tuned | Few-shot | Zero-shot | Hosted (gpt-oss-120b) | Crowd labels |
| --- | --- | --- | --- | --- | --- |
| Valid JSON | 0.989 | 0.995 | 0.995 | 1.000 | 1.000 |
| Control left empty, correctly | 0.892 (116 of 130) | 0.900 (117 of 130) | 0.854 (111 of 130) | 0.554 (72 of 130) | 0.923 (120 of 130) |
| Control missed | 0.377 (20 of 53) | 0.509 (27 of 53) | 0.453 (24 of 53) | 0.057 (3 of 53) | 0.170 (9 of 53) |
| Sample size accuracy | 0.979 (143 of 146) | 0.925 (135 of 146) | 0.925 (135 of 146) | 0.932 (136 of 146) | 0.979 (143 of 146) |
| **Expert null kept** | 0.405 (15 of 37) | 0.351 (13 of 37) | 0.135 (5 of 37) | 0.514 (19 of 37) | 0.946 (35 of 37) |
| Hallucinated values | 0.005 | 0.164 | 0.116 | 0.038 | 0.000 |
| Outputs at the token limit | 1 | 1 | 0 | 0 | none possible |

### What the numbers do not show

- **The gain is in population, intervention and outcomes. For control it is not shown**: both intervals include 0. The
  model misses 20 of the 53 labelled controls. The hosted model misses 3, but it names a control in 58 of the 130 documents where
  the experts marked none.
- **For intervention, only the plain F1 is higher.** Its unique-token F1 is not shown to be higher (+0.022 [-0.015, +0.059] against
  few-shot, +0.021 [-0.021, +0.061] against zero-shot), so that gain may be mostly repeated mentions. The wording rule above
  applies to the mean over the four fields.
- **The known sample size risk is real.** Where the experts gave no clear total, the model kept `null` in only 15 of 37
  documents; the crowd labels of the same documents did so in 35. Few-shot (13) is not clearly different. The hosted model (19) does
  better. As the plan says, the measure is not exact, because the experts missed some numbers too. Still, a sample size from
  this model needs checking.
- **It copies faithfully, which is not the same as being right.** A real phrase in the wrong field does not count as
  hallucinated.
- **It stays below the crowd labels**, the kind of labels it learned from (-0.105 [-0.144, -0.063]).
- **The hosted comparison is for scale only.** The hosted model got the same few-shot prompt as the small one, with low
  reasoning effort. Nothing was adjusted for it, so this is not its best possible score.
- **The 4-bit laptop version of phase 6 was not run on the test set.** These numbers are for the float16 model on Kaggle.
- The limits listed in the plan still apply, above all one training run with one seed and possible earlier exposure to
  the abstracts. The table has many metrics, so single results at the edge of 0 mean little.

### Technical record

- Before scoring, each system had all 183 documents exactly once, the right prompt files and the planned settings. No system
  was run again.
- Invalid outputs: 2 for the fine-tuned model (one reached the token limit, one had broken JSON), 1 each for few-shot and
  zero-shot, 0 for the hosted model. They count as failures.
- The hosted model ran in two sessions, 100 documents on 24 December and 83 on 25 December, because of the daily limit. The
  served model name was always `openai/gpt-oss-120b`, with 38 different system fingerprints, so the provider's setup varied.
- Each system's last batch on Kaggle held 7 documents, because 183 is not a multiple of the batch size.
