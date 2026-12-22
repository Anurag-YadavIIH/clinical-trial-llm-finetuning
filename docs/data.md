# Data: choice, field checks, splits and the locked test set

Phase 1 of the project. Every number below comes from `scripts/field_reliability.py`
(`docs/reliability.json`), `scripts/build_dataset.py` (`docs/dataset_stats.json`) or
`scripts/fetch_medline_meta.py`.

## Which dataset

| Dataset | What is labelled | Size | Licence | Used |
| --- | --- | --- | --- | --- |
| EBM-NLP 2.0 (Nye et al., ACL 2018) | token spans for Participants, Interventions, Outcomes, plus finer types (P: age, sex, sample size, condition; I: drug, surgical, ..., control; O: mortality, pain, ...). Crowd labels on all docs, expert labels on the test docs | 4,993 RCT abstracts | none stated in the repository; BigBio lists it as unknown | yes |
| EBM-NLPmod (Hu et al., Bioinformatics 2023) | P, I, C, O re-annotated on title and Methods only, comparator explicit | 500 EBM-NLP abstracts + 300 others | none stated | no: no PMIDs in the files, Methods sections only |
| PICO-Corpus (Mutinda et al. 2022) | P, I, control, O with finer types | 1,011 breast cancer RCT abstracts | none stated | no: one disease area |
| Evidence Inference 2.0 | intervention, comparator, outcome prompts plus the reported effect | full-text PMC RCTs | MIT | no: no population or sample size, full texts |
| EvidenceOutcomes | outcomes only | 640 abstracts | MIT | no: one field |
| CT-Corpus (Sanchez-Graillet et al. 2022) | arms, participants and results | 211 glaucoma and diabetes abstracts | "other-open" (Zenodo) | no: small, two disease areas |
| PubMed-PICO-Detection (Jin and Szolovits 2018) | sentence labels taken from structured-abstract headings | sentences | none stated | no: sentences, not values |

EBM-NLP is the only corpus that covers population, intervention, outcomes and sample size at
scale and has expert labels to test against. Its licence is unknown, so neither the abstracts
nor the labels are redistributed here: the repository holds code, PMID lists, counts and hashes
only. Anyone rebuilding the data downloads the original archive.

## Which fields are kept

The keep rule was written down before any agreement was measured. A field is kept only if

- (a) its EBM-NLP label means the same thing as the `ExtractedStudy` field, and
- (b) crowd labels agree with expert labels at token-level F1 of at least 0.50 on the doubly
  labelled test documents (183 docs, experts as reference, 95% bootstrap CI over documents).

| Field | EBM-NLP source | Token F1, crowd vs expert [95% CI] | Overlap span F1 | Exact span F1 | Docs with an expert label | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| population | Participants spans | 0.75 [0.71, 0.78] | 0.80 | 0.51 | 183 | keep |
| intervention | Interventions spans not typed Control | 0.69 [0.65, 0.73] | 0.84 | 0.57 | 183 | keep |
| control | Interventions spans typed Control | 0.83 [0.76, 0.87] | 0.74 | 0.66 | 62 | keep, narrowed (see below) |
| outcomes | Outcomes spans | 0.75 [0.72, 0.78] | 0.79 | 0.49 | 183 | keep |
| sample_size | numbers in Participants spans typed Sample size | 0.89 [0.85, 0.92] | 0.94 | 0.83 | 155 | keep |
| study_design | not labelled | n/a | n/a | n/a | 0 | drop |

**Comparator fails part (a).** EBM-NLP types an active comparator (drug A vs drug B) like any
other intervention; only placebo, usual care, no treatment and similar arms carry the Control
type. So the kept field is called `control`, not `comparator`: placebo-type comparators only.
Active comparators end up in `intervention`. Mapping to `ExtractedStudy.comparator` happens in
phase 7 and inherits this limit.

**Study design is dropped.** No EBM-NLP label exists for it, and 4,974 of the 4,993 PMIDs
(99.6%) carry the MEDLINE publication type "Randomized Controlled Trial". A model that always
answers "RCT" would score 99.6%, so the field would measure nothing.

**Exact boundaries are unreliable.** Crowd and expert spans overlap well (span F1 about 0.8)
but share exact boundaries only about half the time. The evaluation in phase 2 therefore
scores token overlap, not exact string match.

## Sample size

`sample_size` is the total headcount, read from the numbers in the Sample size spans
(digits and number words such as "Two hundred and eighty-four"). Abstracts usually give the total
first and then break it down ("142 patients (76 men, 66 women)"), so the first number is taken,
unless a later number is larger. Then the first number is probably one arm, the total is not
stated as one number, and the value is left empty.

- Crowd and expert values agree exactly in 97.9% of the 146 test docs with an expert value.
- Check against the abstract text, 40 random test docs: of the 29 docs with a value, 28 are the total
  headcount and one is an arm size (two equal arms of 13 read as 13). Of the 11 empty docs, 4 list
  several groups with no total, 2 state a headcount that the experts did not label (31, 79), and 5 have
  no headcount found.

**Training labels miss sample sizes.** A sample size is labelled in 59% of training docs but 85% of
test docs (crowd and expert labels alike on the test docs), and 367 training docs (9%) have no
Participants types at all. Among training docs with Participants types but no sample size, 49%
match a simple headcount pattern (such as "79 patients" or "n = 31"), against 32% of the test docs in the same situation. So a null `sample_size` in a crowd doc is often a missing label, not a
missing number. Each record carries two flags (`participants_types_annotated`, `sample_size_span`)
so that the training phase can mask or filter these, a choice made on validation data.

## Splits

| Split | Docs | Labels | Assignment |
| --- | --- | --- | --- |
| train | 3,966 | crowd | hash of PMID, 90% |
| val | 464 | crowd | hash of PMID, 10% |
| test | 183 | expert | all EBM-NLP test docs with complete expert labels |

- 372 crowd docs lack a complete set of labels (spans for all three elements and finer types for
  participants and interventions) and are excluded; without the finer types a doc would look like
  "no control arm, no sample size", which is a label error. 8 test docs lack complete expert labels.
- Validation is crowd-labelled while test is expert-labelled, so validation and test scores are not
  directly comparable; validation is used only to compare settings with each other.

## Leakage checks

- PMID overlap between the crowd pool and the test set: 0.
- Exact duplicates of normalised text: 0.
- Near duplicates (word 5-gram Jaccard at least 0.5): 0 pairs. The highest test-to-train similarity
  is 0.086. A planted near-copy is found at 0.99, so the check works. Near-duplicate groups would be
  kept in one split, and a crowd doc near-duplicating a test doc would be dropped.
- Not checked and not checkable here: whether the base models saw these abstracts in pretraining.
  The abstracts were published from 1965 to 2016 (median 2005) and EBM-NLP has been public since 2018,
  so any model can have seen them, and possibly the labels too.

## The lock

`splits/test_lock.json` holds the SHA-256 of the test PMID list, of the canonical test file
(`data/processed/test.jsonl`: one record per line, sorted by PMID, sorted keys), of the source
archive, and a rules version. `load_split("test")` refuses to run without `allow_test=True` and checks
both hashes. `build_dataset.py` stops without writing if a rebuild would change the test set. Running
the build twice gives identical hashes.

## Rebuild

```bash
mkdir -p data/raw/ebm_nlp
# download ebm_nlp_2_00.tar.gz from https://github.com/bepnye/EBM-NLP into data/raw/ebm_nlp/
# expected sha256: b7357503911ba9f708d04e24c1ab3fe9e0a79833910e53e2472ed21214a44e3f
tar -xzf data/raw/ebm_nlp/ebm_nlp_2_00.tar.gz -C data/raw/ebm_nlp
uv run python scripts/build_dataset.py
uv run python scripts/field_reliability.py
uv run python scripts/fetch_medline_meta.py   # optional: publication types and years
```
