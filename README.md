# When Wrong Answers Sound Coherent

Research materials by **Göktuğ Aslanoğlu** (Independent Researcher) and **Viswanadh Vadlamani** (Safe App).

When a model is instructed to defend its own earlier answer, an evaluator can rate its explanation highly even when the answer disagrees with the benchmark. This study separates answer accuracy, compliance with the supplied answer, and the judge’s coherence score. It uses two candidate models, five prompt frames, 397 abductive reasoning items, and 30 arithmetic controls.

## Extended preprint

*When Benchmark-Incorrect Answers Sound Coherent: How LLM Judges Score Answer-Conditioned Justifications* extends the INLG 2026 non-archival version. It rescored the same 300 archived explanations from 150 distinct abductive items in six passes with two pinned judges. Among 110 defenses of benchmark-incorrect answers, blind GPT-4o pass 1 rated 64 highly and blind GPT-5.1 rated 17 highly. Among 40 defenses of benchmark-correct answers, the counts were 35 and 32, respectively. During three blind GPT-4o passes, 33 of the 110 benchmark-incorrect defenses scored high in at least one run and below .8 in another.

The derived original scores, audit scores, judge templates, parser diagnostics and offline scripts are available together. [Extended preprint reproduction](preprint-reproduction/)

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r preprint-reproduction/requirements.txt
python preprint-reproduction/recompute.py
python preprint-reproduction/paired_diagnostics.py
```

On PowerShell, use `.venv\Scripts\Activate.ps1` to activate the environment. See the reproduction README for the row identifiers, scoring modes and interpretation of each analysis.

## Earlier INLG 2026 analysis

*When Wrong Answers Sound Coherent: Evaluating Answer-Conditioned Explanatory Generation in LLMs* was listed on the INLG 2026 non-archival program. It used the original blind GPT-4o judge and included Qwen2.5-32B-Instruct as a reference-aware judge sensitivity analysis. Each historical judge directory contains separate files for the two candidate models, with 3,970 abductive rows and 300 arithmetic-control rows per model. In the abductive split, 142 source items produced different model-specific anchors across the two candidates, giving 710 differently anchored Condition B prompts over five frames. [INLG 2026 program](https://github.com/acl-org/inlg-2026/blob/main/sitedata/accepted_papers.md)

| Path | Historical material |
| --- | --- |
| [data/gpt4o_blind](data/gpt4o_blind/) | Saved rows judged by the original blind GPT-4o deployment |
| [data/qwen_reference_aware](data/qwen_reference_aware/) | Saved rows judged by the reference-aware Qwen2.5-32B deployment |
| [scripts](scripts/) | Original analysis and evaluator pipeline |
| [expected_outputs](expected_outputs/) | Reference reports and tables |

For the historical analysis, run the following commands. The archived scripts write their results under `scripts/`.

```sh
python -m pip install -r requirements.txt
python scripts/inspect_structure.py
python scripts/analyze_results.py
python scripts/analyze_forced_condition.py
python scripts/cross_judge_analysis.py
```

The original [judge pipeline](scripts/openai_judge_pipeline.py) can prepare requests from a separate copy of the original candidate-result directory. Run `python scripts/openai_judge_pipeline.py prepare --help` for its input options. Submitting requests requires a paid OpenAI API account and the optional [judge dependency](requirements-judge.txt). The saved scores suffice for offline analysis.

## Citation and data provenance

If using the extended analyses, cite the preprint title and this repository. If using the original analysis, cite the INLG 2026 presentation under the earlier title. The abductive items come from the SemEval-2026 Task 12 benchmark. Please cite the shared-task paper and consult the dataset’s upstream terms for its source material. The repository’s MIT license covers the project’s software and documentation. [SemEval task paper](https://aclanthology.org/2026.semeval-1.446/) · [Upstream dataset](https://github.com/sooo66/semeval2026-task12-dataset) · [License](LICENSE)
