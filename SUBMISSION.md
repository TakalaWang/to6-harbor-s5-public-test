# Report to the Harbor examination group

## The group's result
The label is the recorded outcome of a closed examination, not guilt or an assertion about a taxpayer. Empty outcomes are unclosed and excluded, never treated as no change. Before filtering, notebook section 1 counted:

| tax_year | exam_result | count |
| --- | --- | --- |
| 2020 | change | 62 |
| 2020 | no change | 588 |
| 2020 | nan | 50 |
| 2021 | change | 77 |
| 2021 | no change | 573 |
| 2021 | nan | 50 |
| 2022 | change | 53 |
| 2022 | no change | 647 |
| 2022 | nan | 50 |
| 2023 | change | 95 |
| 2023 | no change | 905 |
| 2023 | nan | 60 |

The majority class is learned on 2020–2022 only and then frozen. Every candidate should exceed the 2023 majority accuracy 0.905000; final flag accuracies are shown below, including any failure to beat it.

## What the model learns from
| feature | source | reason | timing |
| --- | --- | --- | --- |
| wages_amt | wages_amt | filed financial scale / amount available before selection | filed Form 1040 |
| wages_prior_year_amt | wages_prior_year_amt | filed financial scale / amount available before selection | prior-year filed Form 1040 |
| agi_amt | agi_amt | filed financial scale / amount available before selection | filed Form 1040 |
| deduction_amt | deduction_amt | filed financial scale / amount available before selection | filed Form 1040 |
| total_tax_amt | total_tax_amt | filed financial scale / amount available before selection | filed Form 1040 |
| withholding_amt | withholding_amt | filed financial scale / amount available before selection | filed Form 1040 |
| prior_year_amended | prior_year_amended | prior filing correction pattern | before current filing |
| wage_change_fraction | wages_amt,wages_prior_year_amt | year-to-year wage movement | current and previous filings |
| deduction_fraction | deduction_amt,agi_amt | deduction relative to income | filing |
| withholding_tax_gap | total_tax_amt,withholding_amt | tax versus prepaid amount | filing |
| wages_amt_missing | wages_amt | distinguish absent amount from actual zero | filing extract |
| wages_prior_year_amt_missing | wages_prior_year_amt | distinguish absent amount from actual zero | filing extract |
| agi_amt_missing | agi_amt | distinguish absent amount from actual zero | filing extract |
| deduction_amt_missing | deduction_amt | distinguish absent amount from actual zero | filing extract |
| total_tax_amt_missing | total_tax_amt | distinguish absent amount from actual zero | filing extract |
| withholding_amt_missing | withholding_amt | distinguish absent amount from actual zero | filing extract |

Amounts are median-imputed using only 2020–2022, with an explicit missing indicator for each amount. True zeros remain zero with indicator 0; missing values have indicator 1 even if the median is zero. Denominators use absolute amount plus 1 to handle zero safely. Scaling is fitted only on training years.
Excluded: return_id (identifier, used only for joining and tie-breaking), filer_zip (residence), synthetic_group (audit only), posted_adjustment_amt (written after closure, leakage), exam_result (target only), tax_year (split only).

## Two candidates, from the record
Read back from MLflow by the supplied export helper; run names are logistic and tree. Accuracy is for final capacity flags, not a separate default 0.5 cutoff.

| run_name | run_id | metrics.accuracy | metrics.baseline_accuracy | metrics.tn | metrics.fp | metrics.fn | metrics.tp | metrics.precision | metrics.recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| logistic | c538b71c5cf74b889e1402460a491cdf | 0.919 | 0.905 | 892.0 | 13.0 | 68.0 | 27.0 | 0.675 | 0.2842105263157894 |
| tree | 9c92d9fcd7aa44feb12a96a6e38e3861 | 0.913 | 0.905 | 889.0 | 16.0 | 71.0 | 24.0 | 0.6 | 0.2526315789473684 |

## Which error costs more for this group, and the list
I weigh missing a changed return more because it leaves the tax as filed and counts as missed in Harbor's yearly report. An unnecessary examination still costs six hours and burdens the taxpayer, so the capacity is a hard limit; within it I choose the candidate recovering most changes, then fewer no-change selections, then name order for a reproducible equal-performance tie. I choose logistic, run c538b71c5cf74b889e1402460a491cdf, from the logged holdout metrics. This is a relative ranking for human review, never an automatic examination.

The final policy selects floor(0.04*N), scores descending and return_id ascending at ties. There is no stricter cutoff: full capacity supports the stated priority on missed changes. The threshold is recalculated on each batch, since it is a capacity quantile rather than a fixed probability. The table records the exact capacity score, tie counts and actual flags. All 500 new returns are exported in outputs/new_returns_list.csv, with 20 selected.

### Checks from the submitted notebook
Notebook sections 1, 4 and 6 generate these checks. Baseline learning and evaluation are distinct:

| purpose | years | eligible_rows | majority_class | accuracy |
| --- | --- | --- | --- | --- |
| learn majority | 2020-2022 | 2000 | 0 | 0.904 |
| evaluate frozen majority | 2023 | 1000 | 0 | 0.905 |

| candidate | year | batch_size | capacity | capacity_score_cutoff | strictly_above | equal | flagged |
| --- | --- | --- | --- | --- | --- | --- | --- |
| logistic | 2023 | 1000 | 40 | 0.4780840902702573 | 39 | 1 | 40 |
| tree | 2023 | 1000 | 40 | 0.5925925925925926 | 28 | 16 | 40 |
| logistic | 2024 | 500 | 20 | 0.522855292686307 | 19 | 1 | 20 |

## Why a return is on the list
For top 2024 return HN-2024-0008, the supplied SHAP cell calculated these main influences relative to its reference: deduction_fraction (2.644043190273115) moved the output up by 2.984 log-odds; wage_change_fraction (-0.6505716441297661) moved the output up by 2.821 log-odds; wages_amt (6020.0) moved the output down by 1.363 log-odds.
These are contributions to the model's output, not findings about the taxpayer; an examiner decides whether to open the return.

| feature | value | push |
| --- | --- | --- |
| deduction_fraction | 2.644043190273115 | 2.984 |
| wage_change_fraction | -0.6505716441297661 | 2.821 |
| wages_amt | 6020.0 | -1.363 |
| withholding_amt_missing | 1.0 | 0.823 |
| wages_prior_year_amt | 17230.0 | 0.728 |
| total_tax_amt | 0.0 | 0.322 |
| withholding_tax_gap | -5810.0 | 0.247 |
| prior_year_amended | 0.0 | -0.066 |
| deduction_amt | 29140.0 | 0.064 |
| withholding_amt | 5810.0 | 0.037 |
| agi_amt | 11020.0 | -0.021 |
| wages_amt_missing | 0.0 | 0.0 |
| wages_prior_year_amt_missing | 0.0 | 0.0 |
| agi_amt_missing | 0.0 | 0.0 |
| deduction_amt_missing | 0.0 | 0.0 |
| total_tax_amt_missing | 0.0 | 0.0 |

## Groups A and B
Chosen candidate's final flags on the same eligible 2023 holdout:

| synthetic_group | selected | eligible | rate_percent |
| --- | --- | --- | --- |
| A | 29 | 663 | 4.374057315233785 |
| B | 11 | 337 | 3.264094955489614 |

The gap is 1.109962 percentage points (higher minus lower). This is a selection-rate disparity needing investigation of feature distributions, label quality and sampling; it does not prove why the gap occurred or that the model is fair. A and B are synthetic, not protected classes, and neither is used for learning. A manager should review this before operational use; do not infer causation from the comparison.

## Two tasks: trained model or prompting
### The cover-sheet summary
Choose prompting with mandatory examiner review. There are no summaries labelled good or bad, so supervised training lacks a target set and would require costly annotation, development and maintenance. Prompting has low initial build cost and small per-summary inference cost, but can invent facts or omit qualifications. Send only permitted minimum case content to an approved course environment; exclude identifiers and unnecessary taxpayer data. The examiner compares every factual statement with the source, corrects omissions and approves before filing; no automatic publication.

### Letters about paying over time, sent to one of three teams
Choose a trained supervised text classifier using the 6,000 letters labelled by answering team. These labels directly support the three-class task; audit inconsistent labels and split by date with duplicate/case isolation before fitting text preprocessing. Training and validation cost more initially than prompting, but inference is cheap and stable at about 40 letters a week; prompting adds recurring inference/review cost and can follow misleading letter text. A wrong team delays the taxpayer, so the mail-room officer reviews low-confidence cases and checks a sample of all routes, escalating uncertainty to a routing lead before forwarding. Use only an approved environment with de-identified necessary text and inspect per-team confusion/recall; the letter dataset was not supplied here, so no trained routing result is claimed.

## Files and limits
Source commit: 760dc30ffdeb38aefaddaf1c897f304e7fdf3cb1. Chosen run: c538b71c5cf74b889e1402460a491cdf. Input Delta versions: {"closed_returns": 32, "new_returns": 13}. Runtime Python 3.12.3; effective packages {"mlflow-skinny": "2.21.3", "numpy": "1.26.4", "pandas": "1.5.3", "scikit-learn": "1.4.2", "shap": "0.49.1"}. Seed 37; row order return_id ascending before training; final rank score descending then return_id ascending. The five deliverables are notebook.py, this report, outputs/runs.csv, outputs/holdout_predictions.csv and outputs/new_returns_list.csv. The prediction CSVs use full float precision directly from evaluated/served arrays.

To regenerate, use the committed notebook in a clean Databricks folder; use serverless environment version 3, Python 3.12, shap==0.49.1 and the recorded supplied package versions. Supply source_sha as the notebook job parameter and run top to bottom. It derives a separate experiment from its own folder, reads both pinned Delta versions, fits only 2020–2022, makes two fresh MLflow runs and exports the three CSVs and this report beside the notebook. It asserts versions, input counts, prohibited-feature exclusion, exact capacities and confusion counts. Retain table history for replay.

Limitations: this is synthetic and holdout-based candidate selection has no independent later-year labelled test; 2024 has no outcomes. No production causal, tax, fairness or routing performance claim is established. Browser-equivalent isolated route: no recorded session was assigned. The operator handles the authorized synthetic Classroom hand-in; no public fork push is performed by this learner run.
