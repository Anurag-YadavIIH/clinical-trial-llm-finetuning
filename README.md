# Clinical Trial Data Extraction with a Fine-Tuned LLM

The goal of this project is to train a small open language model to read the abstract of a clinical trial and return its key facts as structured data: who was studied, what was tested, what it was compared with, what was measured and how many people took part. People who review medical evidence often collect these facts by hand from one paper after another, so a small model that does it reliably, with its mistakes measured openly, could save them a lot of work.

These facts follow PICO, the standard way to describe a clinical study: **P**opulation, **I**ntervention, **C**omparison and **O**utcome. This is a research project, not a tool for clinical use.

In technical terms: fine-tune an open instruct model (1.5B to 3B parameters) with QLoRA on PubMed abstracts, and measure whether it beats prompting the same model and a larger hosted model. The test set is labelled by medical experts.

The model extracts four lists of phrases copied from the abstract (population, intervention, control, outcomes) and the sample size as a number. The fields come from the `ExtractedStudy` schema of a separate project, medical-research-agent, after checking which ones the labels in the EBM-NLP 2.0 dataset support. Comparison is narrowed to placebo-type controls, and study design is dropped because 99.6% of the abstracts are randomised trials. The reasons are in [docs/data.md](docs/data.md).

```bash
uv sync
uv run pytest -q
uv run python scripts/build_dataset.py   # needs the EBM-NLP archive, see docs/data.md
```

## Status

| Phase | State |
| --- | --- |
| 1. Data: dataset choice, field check, PMID splits, locked test set | done, see [docs/data.md](docs/data.md) |
| 2. Evaluation: scorer, metric definitions, checks on validation | done, see [docs/evaluation.md](docs/evaluation.md) |
| 3. Baselines: prompts, scripts and rules | validation done, see [docs/baselines.md](docs/baselines.md) |
| 4. QLoRA training | done, epoch 2 chosen on validation, see [docs/training.md](docs/training.md) |
| Final test of phases 3 and 4, against expert labels | planned, not run, see [docs/final_test.md](docs/final_test.md) |
| 5. Ablation: LoRA rank and training-set size | planned, not run, see [docs/experiments.md](docs/experiments.md) |
| 6. Serving with Ollama | done, 4-bit version runs on a GTX 1050, see [docs/local.md](docs/local.md) |
| 7. Integration into medical-research-agent | not started |

## Results

**These are validation scores, not the final result.** They come from 464 abstracts with crowd labels. The final result will come from 183 abstracts labelled by experts. No model has been run on them yet. How it will be judged is written down in advance in [docs/final_test.md](docs/final_test.md).

| Model | JSON valid | Mean field F1 | Hallucinated values |
| --- | --- | --- | --- |
| Qwen3-1.7B, zero-shot | 0.998 | 0.463 | 0.126 |
| Qwen3-1.7B, few-shot | 0.989 | 0.475 | 0.157 |
| Qwen3-1.7B, fine-tuned (epoch 2) | 1.000 | 0.619 | 0.004 |

Mean field F1 measures how well the extracted words match the labelled words, averaged over the four text fields: 1 is perfect, 0 is no match. On validation, the fine-tuned model is ahead of few-shot prompting by 0.144 (95% interval 0.110 to 0.178) and of zero-shot by 0.156 (0.128 to 0.186). Training took 4 h 47 min on one free Kaggle T4 GPU. Validation loss after each of the three epochs was 0.248, 0.233 and 0.236.

Epoch 2 was chosen by a rule fixed before training: epoch 3 scored 0.622, and when two epochs agree to within 0.005 the earlier one is taken.

What these scores do not show:

- **The final gain may be smaller.** The model learned from crowd labels and will be tested against expert labels. Epoch 2 was also picked on these same documents, so its score is slightly too good.
- **Control is still weak.** The model misses 42% of the labelled controls, and its gain on this field over few-shot is not shown (+0.074, interval -0.054 to +0.199).
- **Few hallucinated values means faithful copying, not correct answers.** A real phrase in the wrong field does not count.
- **Sample size is only half checked.** The model is right in 97% of the documents with a labelled number. It also gives a number in 154 of the 202 documents without one, and only the expert labels can show whether that is a mistake.
- **Part of the gain can be annotation style**, and this is one training run with one seed.

The output files do not record which checkpoint made them, so the epoch numbers rest on the file names and the order in the Kaggle log. All numbers, intervals and limits: [docs/baselines.md](docs/baselines.md) and [docs/training.md](docs/training.md).

## How this was built

Built by Anurag Yadav, with help from Claude Code, an AI coding assistant.

## Data

The abstracts and labels are not in this repository. EBM-NLP has no stated licence and PubMed abstracts are copyrighted, so the repository holds only code, PMID lists and hashes. See [docs/data.md](docs/data.md) for how to download and rebuild the data.
