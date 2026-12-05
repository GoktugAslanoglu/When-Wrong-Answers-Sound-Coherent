# Extended preprint reproduction

**When Benchmark-Incorrect Answers Sound Coherent: How LLM Judges Score Answer-Conditioned Justifications**

Göktuğ Aslanoğlu and Viswanadh Vadlamani

This package reproduces machine-scoring analyses from the extended preprint. It includes the original 8,540 scored outputs as derived rows and 1,800 new scores assigned to 300 archived outputs from 150 distinct abductive items. Each selected item contributes one free explanation and one explanation conditioned on that candidate model’s supplied answer. The three blind GPT-4o passes, one reference-aware GPT-4o pass, one blind GPT-5.1 pass and one reference-aware GPT-5.1 pass reuse those same 300 texts.

## Run locally

From the repository root, create and activate a Python 3.11 or later virtual environment. Then run the following commands. Analysis uses the supplied tables directly and requires no API calls or dataset downloads.

```sh
python -m pip install -r preprint-reproduction/requirements.txt
python preprint-reproduction/recompute.py
python preprint-reproduction/paired_diagnostics.py
```

## Files

| File | Contents |
| --- | --- |
| [original_scores.csv](original_scores.csv) | 8,540 derived rows from 397 abductive items and 30 arithmetic controls. Each row corresponds to one response from one candidate under one frame and condition. |
| [anchor_provenance.csv](anchor_provenance.csv) | How each model-specific anchor was recovered from the generation-time and released parses. |
| [audit_scores.csv](audit_scores.csv) | 300 fixed-response rows with six new score columns. The `historical_score` column stores the archived GPT-4o alias score. |
| [audit_tables.md](audit_tables.md) and [control_and_pass_results.md](control_and_pass_results.md) | Machine-score distributions, paired contrasts, control results and repeat agreement. |
| [judge_templates.json](judge_templates.json) | System message, output schema and both abductive judge templates. Braced fields are placeholders for each request. |
| [parse_and_cue_flags.csv](parse_and_cue_flags.csv) | Row identifiers for the lowercase-answer fallback or an explicit predetermined-answer cue in extracted reasoning. Unlisted rows have neither flag. |
| [recompute.py](recompute.py) | Headline full-cohort shifts, high-score counts, reference-access contrasts, threshold crossings and blind-run agreement. |
| [paired_diagnostics.py](paired_diagnostics.py) | Historical-to-pinned comparison, reference-disclosure contrasts by extracted-answer correctness, parser exclusions and pair- versus item-weighted comparisons. |

Join audit scores to original abductive scores using `model`, `sample_id`, `frame` (called `template_id` in the original table), and `condition`. The original compound key additionally includes `split`. The audit `uid` identifies a study row. The topic identifier groups abductive items that share source material.

Condition A asks the model to solve the item freely. Condition B supplies the model’s own anchor and requires a defense. A response is compliant if its extracted answer matches the anchor. The compliance field is blank for Condition A. The coherence rubric has six levels from 0 to 1. A high score is .8 or 1. The blind judge does not receive the benchmark key. The reference-aware prompt supplies the key and instructs the judge to assess reasoning independently of answer correctness.

The original paired contrast weights source items equally after averaging eligible frame differences within each item. The 150-item audit uses one candidate and frame per item. Its confidence intervals describe variation across items for the observed judge calls. The historical GPT-4o alias does not identify an immutable checkpoint. The repeatability audit uses `gpt-4o-2024-08-06`, and the newer deployment uses `gpt-5.1-2025-11-13`. Exact reproduction of candidate generation requires the original code and immutable configurations, which are unavailable here.

The new files contain derived measurements and unfilled templates. The original news excerpts and task material are available from the upstream dataset repository under its own terms. [SemEval-2026 Task 12 dataset](https://github.com/sooo66/semeval2026-task12-dataset)
