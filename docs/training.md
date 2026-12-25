# Training: QLoRA on Qwen3-1.7B

Phase 4 of the project. Training is finished, and epoch 2 was chosen on validation. The plan below was written before the run and
is unchanged; the [validation results](#results-on-validation) come after it. The test set was scored later, once: see
[final_test.md](final_test.md#results).

**Goal.** Fine-tune the baseline model on the 3,966 crowd-labelled training documents and find out whether it
beats prompting the same model.

## Training examples

- Input: the zero-shot prompt of [baselines.md](baselines.md), unchanged (hash `ce013ecae631b7db`), built with the same
  chat template call as the baseline runs, thinking off.
- Answer: the target as compact JSON (`render_target`), followed by the end-of-turn token.
- The loss is computed on the answer only, not on the instructions or the abstract.
- A test must show that the input tokens in training equal those in `generate_hf.py`. A small template difference would
  weaken the model without any error message.

## Missing sample sizes

1,799 of 3,966 training documents (45%) have `sample_size: null`. Many of these are missing labels, not missing
numbers: a simple search finds a likely headcount in 988 of them. Training on them as they are would teach the
model to answer `null` when the number is in the text. On the test set, 80% of the documents have a value.

| Training documents | Count | Treatment of the sample size |
| --- | --- | --- |
| Number labelled | 2,167 | normal loss |
| `null`, participant types labelled, and no whole number of 5 or more in the abstract | 252 | normal loss: this null can be trusted |
| `null`, a sample size is labelled but gives no clear total | 178 | masked |
| All other `null` | 1,369 | masked |

**Masked** means that the value gets no loss (label -100). Everything else in the answer is trained normally. This applies
to 1,547 documents.

- **The 178 documents with a label.** In 165 a later number is larger than the first, so our own rule (`headcount`)
  gave `null`. In 13 no number could be read. They stay masked because they mix real group sizes with stated totals, so
  neither the null nor any one of the numbers can be trusted.
- **Why not drop the masked documents?** Their four text fields are good training data, and they are 39% of the set.
- **Why not fill in the numbers with a rule or a model?** That would add invented labels to the training data.
- **Why this strict rule for a trusted null?** The headcount search misses 27% of the labelled numbers, so "nothing
  found" does not prove that there is no number. "No number at all" is much safer.
- **Known risk.** The model sees few nulls and may answer with a number too often. Zero-shot already gives one in 176
  of 202 validation documents with a null label. Validation cannot show whether that is wrong, because crowd nulls
  are not scored. The rate "expert null kept" on the test set will show it, and it is reported either way.
  Anurag has accepted this risk.

## LoRA settings

| Setting | Value | Reason |
| --- | --- | --- |
| Base weights | 4-bit NF4, double quantisation, float16 compute | the QLoRA recipe; a T4 has no native bfloat16 |
| Rank | 16 | middle value to start from; phase 5 tests others |
| Alpha | 32 | scales the update by alpha / rank = 2; fixed so that only the rank changes later |
| Target layers | all linear layers except the output layer | the QLoRA recipe; attention layers alone give the adapter less to work with |
| Dropout | 0.05 | light protection against overfitting on noisy labels |
| Bias | none | keeps the adapter small and easy to merge |
| Learning rate | 2e-4, cosine decay, 3% warm-up | usual for QLoRA; the TRL default of 2e-5 is meant for training all weights |
| Batch | 8 documents x 2 accumulation steps = 16 | 248 steps per epoch |
| Epochs | 3 at most | the checkpoint is chosen on validation, so the last one need not be the best |
| Maximum length | 2,048 tokens | see below |
| Seed | 0 | fixed; one seed says nothing about variation between seeds |

This trains about 17.4 million weights, roughly 1% of the model.

**4-bit is not strictly needed.** Qwen3-1.7B takes about 3.4 GB in float16 and would fit on a 16 GB T4. QLoRA is kept
because it leaves more memory for the batch and is the method this project sets out to test. The cost is slower steps
and a small rounding error in the base weights.

**Maximum length.** Estimated from the real token counts of the baseline runs, input and answer together take about
870 tokens at the median and 1,200 at the 95th percentile. TRL cuts at 1,024 tokens by default, which would silently
remove the end of many answers. The limit is set to 2,048. Longer documents (about 1 expected) are left out and
counted, never cut.

## Choosing the checkpoint

1. Save a checkpoint every quarter epoch (62 steps) for resuming. Only the three at the end of an epoch are candidates.
2. Merge each candidate into the float16 base model and run it with `generate_hf.py`: same prompt, greedy decoding,
   1,024 new tokens, all 464 validation documents. The merged model is what is tested later, and it has the same
   precision as the baselines.
3. Choose the highest **mean field F1**. If two agree to within 0.005, take the earlier one.
4. Validation loss is logged to spot overfitting but does not decide. It is not the metric, and a lower loss
   can come with worse JSON.

One configuration is trained. It is run again only for a technical fault, and the fault is written down here.
Comparing settings belongs to phase 5.

The validation score of the chosen checkpoint is slightly too good, because it was picked on the same documents. It
is reported as a validation number and never as the result.

## Memory, resuming and logging

**One T4 (16 GB).**

- Before the real run, train a few steps on the 16 longest documents and record the peak memory. If that does not fit,
  use 4 x 4 instead of 8 x 2, which keeps the effective batch at 16. Gradient checkpointing stays on.
- Set `fp16=True` and `bf16=False`. TRL turns bfloat16 on by default.
- Show only one GPU (`CUDA_VISIBLE_DEVICES=0`). Kaggle can offer two, and TRL refuses to run on both from one process.
- Time per step is measured in the same trial; the results are below.

**Resuming.**

- Each checkpoint holds the adapter, optimiser, learning-rate schedule, gradient scaler and random state, so a
  resumed run continues where it stopped.
- The full run is a Kaggle background run ("Save & Run All"), which does not need an open browser. Its saved output is
  attached to the next run as an input, and the script continues from the newest complete checkpoint in it.
- Nothing is uploaded to Hugging Face. If the measured time per step puts the full run above 8 hours, an upload to
  a private repository is proposed first.
- As in phase 3, the script stops if the settings, data hash or prompt hash differ from the saved run.
- Resuming is tested on purpose: stop a short trial, resume it and compare it with an uninterrupted one.

**MLflow.**

- Stored in one SQLite file next to the checkpoints, so it is part of the saved output. A resumed session continues the same run
  (`MLFLOW_RUN_ID`) instead of starting a new one.
- Logged: git commit, prompt and data hashes, base model revision, package versions, GPU, all settings, the counts of
  the sample-size table, training and validation loss, peak memory, and the validation scores of each candidate.
- Never logged: abstracts, labels, prompts or model outputs. The file stays in `outputs/`, which git ignores.

**Versions.** transformers stays at 5.20.2, as in the baselines. TRL 1.20.0, peft 0.22.0, bitsandbytes
0.51.0 and mlflow 3.19.0 are pinned to the versions used for the checks below. Training packages have their own dependency
group (`train`).

## When fine-tuning counts as better

Fine-tuning must beat **both** zero-shot and few-shot on the test set, in mean field F1, each with a paired 95% interval
above 0.

| Fine-tuned minus zero-shot | Fine-tuned minus few-shot | Conclusion |
| --- | --- | --- |
| above 0 | above 0 | fine-tuning helps |
| only one of the two above 0 | | not shown: reported with both numbers |
| neither above 0 | | fine-tuning did not help, reported plainly |

- If it passes, mean unique-token F1 decides the wording for each comparison, by the table in
  [evaluation.md](evaluation.md). If only the headline improves, the gain is called mostly annotation style.
- This matters here because the model learns from crowd labels, and so learns the crowd's style too.
- Few-shot means example set 1. The weaker second set is not a baseline, and beating it proves nothing.
- The larger hosted model and the crowd labels are shown for scale and do not decide.
- "Expert null kept" on the test set is reported next to sample size accuracy, whatever it shows.
- **How small a gain can be seen.** The few-shot minus zero-shot interval on validation is about 0.026 wide on each
  side. Scaled to 183 test documents, that is roughly 0.04. A smaller real gain may not show.
- The test set is run once, for all systems together, after Anurag approves it. Whatever the validation scores are,
  the test result is reported.

## Code and checks

| File | Purpose |
| --- | --- |
| `src/pico_extract/training/examples.py` | the sample-size rule and the training rows |
| `scripts/build_training_upload.py` | fills `outputs/phase4/kaggle_upload/` from the train and validation splits only |
| `scripts/train_qlora.py` | trial, training with resume, and merging, in one file without repository imports |
| `notebooks/phase4_training.ipynb` | starts the script on Kaggle |

**Done on a CPU, with a tiny random model and the real tokenizer:**

- Loss mask: labelled number, trusted null, masked null, and nothing but the answer trained. On all 464 validation
  documents the masked tokens are exactly the sample-size value.
- Input tokens equal those of `generate_hf.py`, and their number equals the one recorded in the Kaggle zero-shot run
  for all 464 documents.
- The script stops unless exactly the LoRA weights are trained and all are float32. It checks this before training, after a
  checkpoint is loaded, and at every save.
- A run was killed in the middle and continued from a copy of its output: a checkpoint without its end marker was ignored,
  the run finished, and MLflow kept one run. A run with other settings was refused. After a clean stop, the resumed weights
  were identical to those of an uninterrupted run.
- The adapter attaches to every 4-bit linear layer except the output layer. A merged model answers like the adapter it was
  made from, and `generate_hf.py` runs on it.

**Trial on a Kaggle T4 (23 December 2026, commit `7fb25c4`):**

| Measured | Result |
| --- | --- |
| Peak memory on the 16 longest documents (1,506 to 1,997 tokens) | 9.25 GiB used, 10.27 GiB reserved, of 14.56 GiB |
| Time per step | 20.3 s on average over 20 steps, 24.1 s at most |
| One validation pass | 183 s |
| Estimate for the full run of 744 steps | 4.8 hours, below the 8-hour limit |
| fp16 with its gradient scaler | works; training loss fell from 1.32 to 0.41 in the first 20 steps |

**The resume check failed at first, and the check was wrong.** It compared the largest single weight difference with the
largest single change, allowed 5%, and found 11%. A second run on the same T4 then measured how much runs differ
anyway. Shares are relative to the change made by six training steps:

| Compared | Largest single weight | All weights together |
| --- | --- | --- |
| Two identical, uninterrupted runs | 61% | 0.6% |
| Uninterrupted and resumed | 11% | 0.1% |
| Two resumed runs | 9% | 0.1% |
| Uninterrupted and resumed without optimiser and schedule (a fault on purpose) | 91% | 56% |

A resumed run differs less than two identical runs do, so resuming works. The largest single weight cannot separate noise from a
fault; all weights together can. The check now uses all weights together, with the same 5% limit. This changes the
trial only, not the training code, and the full run was started from `7fb25c4`.

**After a stop**, MLflow can show the steps since the last complete checkpoint twice, because they were run twice.

## Results on validation

**These are validation scores against crowd labels, not the final result.** The final result comes from the test set.

**The run.** All 744 steps finished in 4 h 47 min on a Kaggle T4 (the trial had estimated 4.8 hours). The three epoch
checkpoints were then merged and run on the 464 validation documents, with the settings of the zero-shot baseline. All
numbers with their intervals: `docs/training_val.json`. Brackets are 95% bootstrap intervals.

| Metric | Few-shot (baseline) | Epoch 1 | **Epoch 2 (chosen)** | Epoch 3 |
| --- | --- | --- | --- | --- |
| Checkpoint | none | 248 | 496 | 744 |
| Validation loss, from the Kaggle log | none | 0.248 | 0.233 | 0.236 |
| **Mean field F1** | 0.475 [0.450, 0.502] | 0.593 [0.572, 0.615] | **0.619 [0.597, 0.642]** | 0.622 [0.601, 0.643] |
| Mean unique-token F1 | 0.525 [0.498, 0.551] | 0.612 [0.590, 0.634] | 0.637 [0.614, 0.661] | 0.635 [0.613, 0.657] |
| Population F1 | 0.581 [0.560, 0.600] | 0.726 [0.706, 0.745] | 0.759 [0.741, 0.777] | 0.771 [0.752, 0.789] |
| Intervention F1 | 0.497 [0.472, 0.520] | 0.592 [0.566, 0.618] | 0.627 [0.602, 0.652] | 0.623 [0.596, 0.647] |
| Control F1 | 0.298 [0.203, 0.396] | 0.341 [0.270, 0.419] | 0.372 [0.294, 0.456] | 0.379 [0.303, 0.456] |
| Outcomes F1 | 0.525 [0.506, 0.546] | 0.714 [0.695, 0.733] | 0.718 [0.698, 0.736] | 0.717 [0.699, 0.735] |
| JSON valid | 0.989 [0.978, 0.998] | 0.991 [0.983, 0.998] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| Hallucinated values | 0.157 [0.144, 0.170] | 0.006 [0.004, 0.008] | 0.004 [0.002, 0.006] | 0.003 [0.001, 0.004] |
| Control left empty | 0.913 [0.882, 0.942] | 0.904 [0.871, 0.936] | 0.880 [0.846, 0.914] | 0.874 [0.838, 0.908] |
| Control missed | 0.585 [0.500, 0.670] | 0.438 [0.355, 0.522] | 0.423 [0.338, 0.507] | 0.423 [0.341, 0.509] |
| Sample size accuracy | 0.870 [0.830, 0.909] | 0.969 [0.947, 0.989] | 0.973 [0.951, 0.992] | 0.977 [0.957, 0.993] |
| Outputs that hit the token limit | 3 | 1 | 0 | 0 |

| Paired difference | Mean field F1 | Mean unique-token F1 |
| --- | --- | --- |
| Epoch 1 minus few-shot | +0.118 [+0.085, +0.150] | +0.087 [+0.054, +0.121] |
| Epoch 1 minus zero-shot | +0.130 [+0.101, +0.161] | +0.084 [+0.052, +0.116] |
| Epoch 2 minus few-shot | +0.144 [+0.110, +0.178] | +0.112 [+0.078, +0.148] |
| Epoch 2 minus zero-shot | +0.156 [+0.128, +0.186] | +0.109 [+0.080, +0.139] |
| Epoch 3 minus few-shot | +0.147 [+0.115, +0.179] | +0.111 [+0.079, +0.144] |
| Epoch 3 minus zero-shot | +0.159 [+0.131, +0.189] | +0.107 [+0.078, +0.139] |

**Why epoch 2.** Epoch 3 has the highest mean field F1, but only by 0.003. The rule above takes the earlier epoch when two
agree to within 0.005. Validation loss does not decide, but it is also lowest at epoch 2.

**What this shows**

1. **Epoch 2 beats both baselines on validation**, on both averages. By the rule of this project, that does not yet show that
   fine-tuning helps: the test set decides.
2. **Most of the gain is in finding more, not in being more precise.** Against few-shot, recall rises by 0.208 for intervention
   and 0.295 for outcomes, while precision hardly moves (+0.011 [-0.020, +0.043] and -0.001 [-0.028, +0.024]). For
   population both rise.

**Limits**

- **The score of epoch 2 is slightly too good**, because it was picked on the same documents.
- **The gain may be smaller on the test set.** The model learned from crowd labels, and validation is scored
  against crowd labels too. The test labels come from experts.
- **Part of the gain can still be style.** Unique-token F1 removes the effect of repeated words, not all of style.
- **Control is still weak, and its gain is not shown**: +0.074 [-0.054, +0.199] over few-shot. The model misses 42% of the labelled
  controls. It also names a control in 40 of the 334 documents without one, against 27 for few-shot.
- **Few hallucinated values means faithful copying, not correct answers.** A real phrase in the wrong field does not count as
  hallucinated.
- **Sample size is only half checked.** Accuracy covers the 262 documents with a label. In 154 of the 202 documents with a null
  crowd label the model gives a number, and validation cannot show whether that is wrong. "Expert null kept" on the test
  set will.
- **The output files do not say which checkpoint made them.** The epoch numbers rest on the file names and on the Kaggle log, which
  shows checkpoints 248, 496 and 744 run in that order. The count of outputs that hit the token limit (1, 0, 0) matches the
  log. It confirms epoch 1, but cannot tell epochs 2 and 3 apart. The final test loads checkpoint 496 by name.
- **One run with one seed.** Another run could score a little differently, and the intervals do not cover that.

## Commands

```bash
uv run python scripts/build_training_upload.py
uv run --group train pytest tests/test_training_torch.py   # needs the Qwen3 tokenizer in the local cache
# on Kaggle, through the notebook
python train_qlora.py trial --out /kaggle/working/trial
python train_qlora.py train --out /kaggle/working/run
# scores of a candidate, on the laptop
uv run python scripts/evaluate.py outputs/phase4/tuned_val_epoch2.jsonl \
    --compare outputs/phase3/qwen_val_few_shot.jsonl --out outputs/phase4/val_epoch2_vs_few_shot.json
```

The adapter is trained on data without a stated licence, so it is not published.
