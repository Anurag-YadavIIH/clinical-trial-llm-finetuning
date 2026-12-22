# pico-extract-llm

Fine-tune a small open instruct model (1.5B to 3B parameters) with QLoRA to extract structured study data from PubMed abstracts, and measure honestly whether it beats prompting the same model and a larger hosted model.

Target fields come from the `ExtractedStudy` schema in medical-research-agent. After checking the labels in EBM-NLP 2.0, four are kept as lists of verbatim spans (population, intervention, control, outcomes) plus sample size as a number. Comparator is narrowed to placebo-type controls, and study design is dropped (99.6% of the abstracts are RCTs). The reasons are in [docs/data.md](docs/data.md).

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
| 3. Baselines | not started |
| 4. QLoRA training | not started |
| 5. Ablation | not started |
| 6. Serving with Ollama | not started |
| 7. Integration into medical-research-agent | not started |

## Results

No model has been run yet. This table stays empty until a run produces numbers.

| Model | JSON valid | Mean field F1 | Hallucinated values |
| --- | --- | --- | --- |
| | | | |

## Data

The abstracts and labels are not in this repository. EBM-NLP has no stated licence and PubMed abstracts are copyrighted, so the repository holds only code, PMID lists and hashes. See [docs/data.md](docs/data.md) for how to download and rebuild the data.
