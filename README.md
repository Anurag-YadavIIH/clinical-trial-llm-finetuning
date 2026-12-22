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
| 3. Baselines: prompts, scripts and rules | validation done, test run open, see [docs/baselines.md](docs/baselines.md) |
| 4. QLoRA training | plan and code written, nothing trained yet, see [docs/training.md](docs/training.md) |
| 5. Ablation | not started |
| 6. Serving with Ollama | not started |
| 7. Integration into medical-research-agent | not started |

## Results

Validation results only (464 abstracts, crowd labels). Test results against expert labels follow after fine-tuning. Intervals and discussion: [docs/baselines.md](docs/baselines.md).

| Model | JSON valid | Mean field F1 | Hallucinated values |
| --- | --- | --- | --- |
| Qwen3-1.7B, zero-shot | 0.998 | 0.463 | 0.126 |
| Qwen3-1.7B, few-shot | 0.989 | 0.475 | 0.157 |

## How this was built

Built by Anurag Yadav, with help from Claude Code, an AI coding assistant.

## Data

The abstracts and labels are not in this repository. EBM-NLP has no stated licence and PubMed abstracts are copyrighted, so the repository holds only code, PMID lists and hashes. See [docs/data.md](docs/data.md) for how to download and rebuild the data.
