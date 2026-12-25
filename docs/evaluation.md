# Evaluation: what is measured and how

Phase 2 of the project. The scorer was written and checked before any model was run, so no
definition here was chosen after seeing a result. Code: `src/pico_extract/evaluation/`. Tests with
hand-computed cases: `tests/test_evaluation.py`.

## Output format

Every system returns one JSON object per abstract, with exactly these five keys:

| Key | Type | Empty means |
| --- | --- | --- |
| `population`, `intervention`, `control`, `outcomes` | list of strings copied from the abstract, none blank | `[]` |
| `sample_size` | whole number, at least 1 | `null` |

The JSON Schema is `SCHEMA` in `schema.py`. Parsing is strict and repairs nothing. Text around the
JSON, a missing, extra or repeated key, or a wrong type makes the whole output invalid. Only
whitespace around the object is allowed.

**JSON validity rate** = valid outputs / all documents. Invalid outputs are also counted by reason:

- `not_json`: cannot be parsed, for example cut off or surrounded by chat text
- `schema`: parses, but breaks the schema
- `fenced`: would be valid without its Markdown code fence. It is still a failure. It is counted
  separately so that a formatting habit is not mistaken for a model that cannot do the task.

**Invalid output is a failure, never a skip.** All its target tokens count as missed, its sample size
counts as wrong, and an empty control does not count as correctly left empty. A document with no
output at all stops the scorer with an error, because the run is unfinished.

## Token overlap: precision, recall, F1

Exact string match is not used: in phase 1, crowd and expert spans shared exact boundaries only about
half the time. For each text field:

1. **Tokens.** Lower-case the string and take each run of letters or digits. Punctuation only
   separates tokens: `LNG/EE, 3.5 mg` gives `lng ee 3 5 mg`. Common words such as "of" are kept.
2. **Repeated values are dropped.** Strings with the same tokens count once (`EE`, `ee`, `EE.`), in
   the target and in the prediction. The target builder already removes repeated mentions, so a
   repeat should neither help nor hurt. The number dropped is kept in the report.
3. **Repeated words are kept.** The remaining strings of the field form one bag of tokens with counts:
   `pain` and `chronic pain` give pain x2, chronic x1.
4. **Shared tokens.** Each token matches as often as it occurs in both bags, the smaller of the two
   counts. Saying a word more often than the target does lowers precision.
5. **Scores.** Add up shared, predicted and target tokens over all documents, then
   precision = shared / predicted, recall = shared / target, F1 = 2 x shared / (predicted + target).

Worked example. Target: `pain`, `chronic pain`. Predicted: `pain`, `Pain.`, `abdominal pain`, `FEV1`.
The repeat `Pain.` is dropped. Target bag: pain x2, chronic (3 tokens). Predicted bag: pain x2, abdominal,
fev1 (4 tokens). Shared: 2. Precision 2/4, recall 2/3, F1 4/7.

**Mean field F1**, the plain average of the four F1 scores, is the headline metric. It is the one to
use for choosing settings on validation in phases 4 and 5.

Limits:

- Word order and string boundaries are ignored. `drug A plus drug B` as one string or as two gives
  the same score.
- Documents with more labelled text weigh more, because counts are summed.
- An invalid output adds no predicted tokens, so it lowers recall and F1 but not precision. Read
  precision next to the validity rate.
- This is not the token F1 of `docs/data.md`, which compares token positions in the abstract. The two
  numbers must not be compared with each other.

## Unique-token F1: content or annotation style?

**Problem.** The targets list every labelled mention, and mentions overlap: `drug X` and `drug X or placebo`
are both in the list. A correct but concise answer therefore loses recall on the headline metric. On
validation, keeping only the longest target value of each field has precision 1.0 but a mean field F1 of just
0.713. A model could gain by learning to list mentions the way the annotators did, without understanding the
abstracts any better.

**Secondary metric.** Unique-token F1 is the same calculation, except that each distinct token counts once per
document and field. It is reported per field and as a plain average over the four fields (mean unique-token
F1), with the same intervals and paired comparison. The headline metric and its definition do not change.

Worked example. Target: `drug X`, `drug X or placebo`. Predicted: `drug X or placebo`.
Mean field F1 counts 4 shared, 4 predicted and 6 target tokens: F1 8/10. Unique-token F1 counts 4, 4 and 4: F1 1.

**How to read the two together.** This was written before any model was run. For fine-tuned minus few-shot,
using the paired intervals:

| Mean field F1 | Mean unique-token F1 | Conclusion |
| --- | --- | --- |
| improves | improves | the fine-tuned model finds more of the right content |
| improves | does not improve | the gain is mostly annotation style, and is reported that way |
| does not improve | improves | better content but a different listing style; the headline result is still "no improvement" |
| does not improve | does not improve | fine-tuning did not help |

"Improves" means that the 95% interval of the difference lies above 0.

**Limit.** Unique-token F1 removes the effect of repeating words, not all of style. The longest value alone
still scores only 0.809, because other mentions contain words that it lacks. An improvement in both metrics can
still be partly style, for example by listing more separate mentions.

## Rule for the phase 3 prompts

- Zero-shot and few-shot prompts must state the labelling convention: copy every distinct mention verbatim from
  the abstract. Without it, the base model would lose points for a rule it was never told.
- **Few-shot is the main baseline, and fine-tuning must beat it.** Its examples show the annotation style, so it
  is the fairest comparison. Beating only zero-shot is not enough to claim that fine-tuning helps.

## Empty fields

Control is empty in 75% of training documents and 72% of validation documents (334 of 464). When both
sides are empty there are no tokens, so nothing is added to F1, and F1 cannot show whether a model
knows when to stay silent. Three rates show it for every text field:

| Rate | Among documents where the target is | Counts |
| --- | --- | --- |
| left empty | empty | valid output, field empty |
| invented | empty | valid output, field has a value |
| missed | not empty | field empty, or output invalid |

Left empty and invented add up to 100% only if every output is valid; the rest is invalid output. A value
such as `["none"]` counts as invented, because the format for "no control" is `[]`.

Validation labels come from the crowd, so some "invented" controls may be real ones that the crowd did not
label. The rate is safe for comparing systems, but it can overstate the absolute error.

## Sample size

- **Accuracy** = exact matches / documents with a labelled sample size (262 of 464 in validation).
  `null` or an invalid output counts as wrong there.
- **Null crowd label:** not scored. Phase 1 showed that these are often missing labels. The report
  only counts how often the system gave a number.
- **Null expert label (test only):** reported as its own rate, "expert null kept", and never mixed into
  accuracy. Phase 1 found 2 headcounts that the experts had not labelled among 11 such documents that were
  checked, so this rate is not exact either.

## Hallucinated values

**Hallucinated-value rate** = predicted strings not found in the abstract / all predicted strings, after
dropping repeats. Before the search, both sides are lower-cased and each run of whitespace becomes one space.
Punctuation must match.

One rule was added: a match may not start or end inside a word, so `pain` is not found in "Spain". It
costs nothing on correct data: all 66,993 label values in train and validation are still found.

- The rate measures copying, not correctness. A real phrase put in the wrong field is not a hallucination
  here (it lowers precision), and a correct paraphrase is one.
- It is undefined when nothing is predicted, and an invalid output contributes no values.
- A sample size is checked separately (`sample_size.not_found`): the number must appear in the abstract as
  digits or words. A correct sum of two arm sizes is flagged, so this is not a pure error rate.

## Uncertainty

**Confidence intervals.** Documents are drawn with replacement 2,000 times (seed 0) and every metric is
recomputed from the summed counts. The interval runs from the 2.5th to the 97.5th percentile. Documents are
drawn, not tokens, because tokens from one abstract are not independent.

**Comparing two systems.** Each resample scores both systems on the same drawn documents and takes the
difference. This removes the noise from some abstracts being harder for everyone. If the interval of the
difference excludes 0, the difference is larger than the choice of documents explains. Two overlapping
separate intervals do not show that two systems are equal.

Limits:

- The interval covers the choice of documents only, not training seeds or random decoding.
- The report has 39 metrics, so in a comparison some will exclude 0 by luck. Conclusions rest on mean field F1;
  the others explain it.
- A score of exactly 0 or 1 on every document gives an interval of zero width. That does not mean certainty.
- If a metric is undefined in some resamples, they are left out and their number is reported.

## Check of the scorer on validation

`scripts/check_scorer.py` scores made-up predictions on the 464 validation documents. No model is involved.
Full numbers with intervals: `docs/scorer_check.json`.

| Made-up system | JSON valid | Mean field F1 [95% CI] | Mean unique-token F1 [95% CI] | Control left empty | Control missed | Sample size accuracy | Hallucinated |
| --- | --- | --- | --- | --- | --- | --- | --- |
| The target itself | 1.000 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 | 0.000 | 1.000 | 0.000 |
| Target, overlapping mentions removed | 1.000 | 0.955 [0.951, 0.959] | 1.000 [1.000, 1.000] | 1.000 | 0.000 | 1.000 | 0.000 |
| Target, longest 3 values | 1.000 | 0.915 [0.910, 0.920] | 0.949 [0.945, 0.953] | 1.000 | 0.000 | 1.000 | 0.000 |
| Target, longest value only | 1.000 | 0.713 [0.701, 0.724] | 0.809 [0.801, 0.817] | 1.000 | 0.000 | 1.000 | 0.000 |
| Always empty | 1.000 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.000 | 1.000 | 0.000 | undefined |
| Target of another document | 1.000 | 0.058 [0.051, 0.065] | 0.065 [0.059, 0.073] | 0.704 | 0.762 | 0.008 | 0.988 |
| Whole abstract in every field | 1.000 | 0.150 [0.146, 0.155] | 0.199 [0.194, 0.204] | 0.000 | 0.000 | 0.000 | 0.000 |
| Target, every second output cut off | 0.500 | 0.670 [0.616, 0.716] | 0.672 [0.619, 0.717] | 0.509 | 0.523 | 0.473 | 0.000 |

"Overlapping" means that a longer kept value already contains all the words of the shorter one, in any order.
If the shorter value must appear inside the longer one as a phrase, fewer values are removed and mean field F1
is 0.968. "Longest" is measured in tokens, after repeated values are dropped.

- The three concise versions contain only correct values. What they lose on mean field F1 is style and detail,
  which is why the second metric exists.
- "Always empty" leaves every empty control empty, which looks perfect on its own. Only F1 and "missed" show
  that it does nothing.
- "Whole abstract" never hallucinates and has recall 1.0. Only precision shows that it is useless. No single
  number here is safe to read alone.
- The 0.058 of shuffled targets (0.065 on unique tokens) is what common words earn by chance. A score near it means no skill.

## Plan: crowd-versus-expert reference

Run on 25 December 2026 with the final test. The crowd labels score a mean field F1 of 0.707, see
[final_test.md](final_test.md#results). The plan below is unchanged.

**Question.** How well do human crowd labels score on this metric? The model learns from crowd labels and is
tested against expert labels, so its score needs a human number next to it.

**Method.**

1. For each of the 183 test documents, build a record from the crowd labels with the same function that builds
   the targets: `record(root, pmid, "crowd")` in `scripts/build_dataset.py`.
2. Write its `target` as JSON into an outputs file, as if a system had produced it.
3. Score it against the locked expert targets with `scripts/evaluate.py --split test --allow-test`.
4. Report it as its own row, "crowd labels", with the same intervals, and compare each model with it in
   the paired way.

**When.** Together with the first test-set run in phase 3. It reads test labels, so it needs Anurag's go-ahead.
No setting may change because of it.

**How to read it.**

- It is a reference, not a ceiling. A model can average out crowd mistakes and score higher.
- It is not the score of one person: the crowd labels combine several workers by voting.
- JSON validity will be 1.0 and the hallucinated rate close to 0 by construction, so those two say nothing about
  the crowd.
- A crowd `null` sample size counts as wrong where the experts have a number, as for any system.
- The phase 1 agreement (token F1 0.69 to 0.83) uses token positions. It does not predict this score.

## Commands

```bash
uv run python scripts/check_scorer.py
uv run python scripts/evaluate.py outputs/system_a.jsonl
uv run python scripts/evaluate.py outputs/system_a.jsonl --compare outputs/system_b.jsonl --out outputs/report.json
```

An outputs file has one line per document: `{"pmid": "...", "output": "<raw model text>"}`. Outputs quote
abstracts, so they stay in `outputs/`, which git ignores.
