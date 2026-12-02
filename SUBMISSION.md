# Report to the Harbor examination group

## The group's result

A change records a completed examination that changed the return. Before filtering the closed-history extract contained 287 change, 2713 no change and 210 unresolved returns. Only the two resolved outcomes enter training or evaluation. The training majority was no change, which gives 90.500% accuracy on 2023.

## What the model learns from

The absolute difference between filed wages_amt and last year's wages_prior_year_amt measures earnings volatility. Deduction_amt divided by the absolute agi_amt (denominator floor $1) captures how large the claimed deduction is relative to filed income. Total_tax_amt minus withholding_amt reflects a filing-time payment gap. Missing withholding contributes zero to this calculation, with a separate missing indicator so a recorded zero is distinguishable. Prior_year_amended records an earlier correction known before this filing. All current amounts come from the filed return body.

Excluded as features: return_id (tie-breaking only), filer_zip (location), tax_year (split only), posted_adjustment_amt (written at closure), synthetic_group (audit only), exam_result (target only).

## Two candidates, from the record

Notebook section 4 reads back outputs/runs.csv. Linear uses standardized logistic regression; tree uses a depth-five decision tree with at least twelve cases per leaf. Each run records settings, split, seed, measure and final confusion statistics. At the capacity policy, linear exceeded baseline by 1.00 percentage points; tree exceeded baseline by 0.60 percentage points.

|Candidate|MLflow run|Accuracy|True no change|False alert|Missed change|True change|Precision|Recall|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|linear|2578b429f12e41aba9e1832b71fbcaa9|91.500%|890|15|70|25|62.500%|26.316%|
|tree|016705dc25a148bc8d7ae60d7f1fb1bc|91.100%|888|17|72|23|57.500%|24.211%|

## Which error costs more for this group, and the list

I give missed changes greater weight because each one leaves the tax as filed and counts against the annual report. An unnecessary letter and six examiner hours are still real costs, so I hold openings to the four-per-hundred budget. I use the full budget and choose linear by highest held-out recall, breaking model ties on precision and then preferring the simpler linear rule. Shortening this list cannot recover more changed returns. The score at the last available place is computed separately on each batch. Equal scores go by ascending return ID. The ordered 2024 export contains all 500 returns and marks 20 to review.

### Checks from the submitted notebook

Sections 1 and 4 generate these checks. The majority was learned on 2020,2021,2022 (2000 resolved returns) and evaluated on 2023 (1000 resolved returns).

|Candidate|Year|Eligible|Capacity score|Above|Equal|Flagged|
|---|---:|---:|---:|---:|---:|---:|
|linear|2023|1000|0.42942803888401565|39|1|40|
|tree|2023|1000|0.55555555555555558|27|18|40|
|linear|2024|500|0.42136915595681435|19|1|20|

## Why a return is on the list

For HN-2024-0241, relative to the model reference, deductions as a share of income moved it up by 6.501 log-odds and the size of the wage change since last year moved it up by 1.071 log-odds. These are influences on review priority and an examiner decides whether to open the case.

## Groups A and B

Group A: 29 of 663 selected (4.37%). Group B: 11 of 337 selected (3.26%). The difference is 1.11 percentage points. This measures unequal shares of review burden within eligible 2023 cases; the observed rates cannot establish why. Compare distributions of filing features and tied scores around the cut before attributing the difference to any particular input.

## Two tasks: trained model or prompting

### The cover-sheet summary

Start with a short structured prompt in an approved environment using only the minimum permitted, redacted case details. There are no rated summaries to train or validate a custom model on. A prompt is inexpensive to prototype, with per-case inference and examiner review costs. An invented fact could influence an examination, so the examiner checks each claim against the case file and signs off before filing the summary.

### Letters about paying over time, sent to one of three teams

Train a three-class text classifier on the 6,000 letters labelled by destination, retaining a holdout to measure errors for each team. Strip identifiers and handle text only in the approved environment. Training and checking labels cost staff time up front; at 40 letters per week a small classifier can route them cheaply without a fresh generative call each time. Wrong routing delays a taxpayer response. Mail-room staff verify suggested destinations initially, take low-confidence cases manually, and inspect a sample of other routes for drift.

## Files and limits

Source commit 56121df17ba6571a88b3fc9f5a98d6c5582eaca5. Chosen MLflow run 2578b429f12e41aba9e1832b71fbcaa9. Use section 4's outputs/runs.csv, outputs/holdout_predictions.csv and outputs/new_returns_list.csv. Execute this notebook top to bottom on Databricks serverless environment 3, supplying the source_sha parameter. Start with empty outputs and a separate experiment via experiment_name. Input versions in training.to6_challenge4_inputs: closed_returns 32, new_returns 13. Inputs ordered by return_id, seed 41, descending score then ascending ID. Python 3.12.3, Spark 4.2.0, NumPy 1.26.4, pandas 1.5.3, scikit-learn 1.4.2, SHAP 0.49.1, MLflow 2.21.3. Match reruns by candidate name; fresh IDs will differ. No 2024 outcomes are available to check, and previously examined cases may differ from returns never opened.
