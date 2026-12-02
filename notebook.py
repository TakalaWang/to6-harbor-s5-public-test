# Databricks notebook source
# MAGIC %md
# MAGIC # The Harbor group's list
# MAGIC Follow CHALLENGE.md. These headings are a starting point; implement and check each stage yourself.
# MAGIC
# MAGIC Use the assigned serverless Python 3.12 environment. It supplies Spark, MLflow and scikit-learn.
# MAGIC Check the runtime, install SHAP, then restart Python before setup.

# COMMAND ----------
import sys

if sys.version_info[:2] != (3, 12):
    raise RuntimeError(f"Select the assigned serverless Python 3.12 environment, then rerun. Current: {sys.version}")

# COMMAND ----------
# MAGIC %pip install shap==0.49.1

# COMMAND ----------
dbutils.library.restartPython()

# COMMAND ----------
# Given browser setup
import hashlib
from pathlib import Path

INPUT_SCHEMA = "training.to6_challenge4_inputs"
CLOSED_TABLE = f"{INPUT_SCHEMA}.closed_returns"
NEW_TABLE = f"{INPUT_SCHEMA}.new_returns"
workspace_user = spark.sql("SELECT current_user() AS username").first()["username"]
dbutils.widgets.text("experiment_name", "harbor-s5-fresh-20261202-learner-mlflow")
EXPERIMENT = f"/Users/{workspace_user}/" + dbutils.widgets.get("experiment_name")  # your MLflow experiment for this task
OUTPUT_SCHEMA = "training.to6_c4_" + hashlib.sha256(workspace_user.encode("utf-8")).hexdigest()[:12]  # if you save tables
# This notebook's own folder, found when the cell runs: no path is typed into this file, so none is pushed.
_notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
TASK_ROOT = Path("/Workspace" + _notebook_path).parent
OUTPUTS = TASK_ROOT / "outputs"  # your exports go here
print({"closed": CLOSED_TABLE, "new": NEW_TABLE, "output_schema": OUTPUT_SCHEMA,
       "outputs": "outputs/ beside this notebook"})

# COMMAND ----------
# MAGIC %md
# MAGIC ## 1. Know the group's result
# MAGIC See CHALLENGE.md, outcome 1, and rule 4.

# COMMAND ----------
import sys
import platform
import numpy as np
import pandas as pd
import mlflow
import sklearn
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix

def read_version(table, version):
    return spark.read.option("versionAsOf", version).table(table).orderBy("return_id").toPandas().set_index("return_id", verify_integrity=True)

history = read_version(CLOSED_TABLE, 32)
new = read_version(NEW_TABLE, 13)
assert new.tax_year.eq(2024).all() and len(new) == 500
counts = history.exam_result.fillna("open").value_counts()
assert set(counts.index) == {"change", "no change", "open"}
closed = history.dropna(subset=["exam_result"])
train = closed.loc[closed.tax_year.between(2020, 2022)]
hold = closed.loc[closed.tax_year == 2023]
assert set(train.tax_year) == {2020, 2021, 2022}
majority = train.exam_result.mode().iat[0]
baseline = hold.exam_result.eq(majority).mean()
print(counts, majority, baseline)

# COMMAND ----------
# MAGIC %md
# MAGIC ## 2. Choose what the model may learn from
# MAGIC See CHALLENGE.md, outcome 2, and rules 1 to 3.

# COMMAND ----------
def features(frame):
    result = pd.DataFrame(index=frame.index)
    result["wage_shift"] = (frame.wages_amt - frame.wages_prior_year_amt).abs()
    result["deduction_share"] = frame.deduction_amt / frame.agi_amt.abs().clip(lower=1)
    result["withholding_gap"] = frame.total_tax_amt - frame.withholding_amt.fillna(0)
    result["withholding_missing"] = frame.withholding_amt.isna().astype(int)
    result["prior_amendment"] = frame.prior_year_amended
    return result.astype(float)

X_train = features(train)
y_train = train.exam_result.eq("change").astype(int)
X_hold = features(hold)
X_new = features(new)
actual = hold.exam_result.eq("change").astype(int)

# COMMAND ----------
# MAGIC %md
# MAGIC ## 3. Train and record two candidates
# MAGIC See CHALLENGE.md, outcome 3, and rules 5 and 6.
# MAGIC Record each candidate as its own run in `EXPERIMENT`. Call the helper below after logging both final runs' metrics.

# COMMAND ----------
models = {
    "linear": make_pipeline(StandardScaler(), LogisticRegression(random_state=41, max_iter=1000)),
    "tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=12, random_state=41),
}
for model in models.values():
    model.fit(X_train, y_train)

# COMMAND ----------
# Given: export just this execution's two MLflow runs. Call after both are finished.
import mlflow
import pandas as pd


def export_candidate_runs(first_run_id, second_run_id):
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None or first_run_id == second_run_id:
        raise ValueError("Use two distinct finished runs from this experiment.")
    rows = []
    for run_id in (first_run_id, second_run_id):
        run = mlflow.get_run(run_id)
        if run.info.status != "FINISHED" or run.info.experiment_id != experiment.experiment_id:
            raise ValueError("A candidate run is unfinished or belongs to another experiment.")
        row = {"run_id": run_id, "run_name": run.data.tags.get("mlflow.runName")}
        row.update({f"params.{k}": v for k, v in run.data.params.items()})
        row.update({f"metrics.{k}": v for k, v in run.data.metrics.items()})
        rows.append(row)
    OUTPUTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUTS / "runs.csv", index=False)

# COMMAND ----------
# MAGIC %md
# MAGIC ## 4. Set the group's list
# MAGIC See CHALLENGE.md, outcome 4, and rule 7.

# COMMAND ----------
def rank_batch(model, X):
    scored = pd.DataFrame({"change_score": model.predict_proba(X)[:, list(model.classes_).index(1)]}, index=X.index).reset_index()
    scored = scored.sort_values(["change_score", "return_id"], ascending=[False, True]).reset_index(drop=True)
    k = len(scored) * 4 // 100
    cutoff = scored.at[k - 1, "change_score"]
    scored["selected"] = (scored.index < k).astype(int)
    checks = dict(n=len(scored), cutoff=cutoff, above=int((scored.change_score > cutoff).sum()), equal=int((scored.change_score == cutoff).sum()), flagged=int(scored.selected.sum()))
    return scored, checks

mlflow.set_experiment(EXPERIMENT)
predictions, checks, ids = {}, {}, {}
for name, model in models.items():
    scores, checks[name] = rank_batch(model, X_hold)
    scores["actual_change"] = scores.return_id.map(actual)
    tn, fp, fn, tp = confusion_matrix(scores.actual_change, scores.selected, labels=[0, 1]).ravel()
    with mlflow.start_run(run_name=name) as run:
        ids[name] = run.info.run_id
        mlflow.log_params({"family":type(model.steps[-1][1] if name=="linear" else model).__name__, "setting":"scaled C=1 max_iter=1000" if name=="linear" else "depth=5 min_leaf=12", "seed":41, "split":"2020-22 train; 2023 closed holdout", "measure":"change recall at top 4 percent; ID ascending ties"})
        mlflow.log_metrics(dict(tn=tn, fp=fp, fn=fn, tp=tp, accuracy=(tn+tp)/len(scores), precision=tp/max(tp+fp,1), recall=tp/max(tp+fn,1)))
    predictions[name] = scores.assign(run_id=ids[name])
export_candidate_runs(ids["linear"], ids["tree"])
records = pd.read_csv(OUTPUTS / "runs.csv").set_index("run_name")
winner = max(models, key=lambda n:(records.loc[n,"metrics.recall"], records.loc[n,"metrics.precision"], n=="linear"))
ranking, checks["new"] = rank_batch(models[winner], X_new)
ranking.to_csv(OUTPUTS / "new_returns_list.csv", index=False)
pd.concat(predictions.values())[["run_id","return_id","change_score","selected","actual_change"]].to_csv(OUTPUTS / "holdout_predictions.csv", index=False)

# COMMAND ----------
# MAGIC %md
# MAGIC ## 5. Make the list defensible
# MAGIC See CHALLENGE.md, outcome 5, and rules 3 and 8.
# MAGIC The given cell below shows each feature’s contribution for one return, for either model type: call
# MAGIC `pushes(model, X_train, X_return)` with your chosen model (or its pipeline), the training rows
# MAGIC it learned from, and a one-row table for the return. Read the unit it prints before you
# MAGIC write a number: a logistic regression's pushes are in log-odds, a tree's in score.
# MAGIC
# MAGIC For example, if your 2024 feature table is indexed by return ID, take the top return
# MAGIC from your final list and pass `X_2024.loc[[top_return_id], X_train.columns]` as the one-row
# MAGIC input. Use the same feature columns and order as during training.
# MAGIC
# MAGIC SHAP comes from the `%pip install shap` cell at the top. Each call prints a line that starts
# MAGIC "Background dataset has … Subsampling to 100": it is normal.

# COMMAND ----------
# Given: each feature's push on one return's output, from SHAP, for a logistic regression or a tree.
import pandas as pd

try:
    import shap
except ImportError:
    raise ImportError("Run the pinned %pip install cell at the top, then the restartPython cell. "
                      "Rerun setup and your model cells before this cell.")


def pushes(model, X_train: pd.DataFrame, X_return: pd.DataFrame, *, change_label=None) -> pd.DataFrame:
    """How far each feature moved X_return's output from that of a return with average values.

    model: a fitted LogisticRegression or DecisionTreeClassifier, or a Pipeline ending in one.
    X_train: the training features. X_return: one row with the same columns in the same order.
    A pipeline must preserve the feature names and order (for example, a StandardScaler).
    For a different label encoding, pass the fitted class that means change as change_label.
    """
    if len(X_return) != 1 or not X_return.columns.equals(X_train.columns):
        raise ValueError("Supply one return with the training features in the same order.")
    steps = getattr(model, "steps", None)
    estimator = steps[-1][1] if steps else model
    classes = list(estimator.classes_)
    if change_label is None:
        change_label = "change" if "change" in classes else 1
    if len(classes) != 2 or change_label not in classes:
        raise ValueError("Supply a binary classifier and set change_label to the class that means change.")
    change_index = classes.index(change_label)

    background, row = X_train, X_return
    if steps and len(steps) > 1:
        preprocessing = model[:-1]
        if (not hasattr(preprocessing, "get_feature_names_out")
                or list(preprocessing.get_feature_names_out()) != list(X_train.columns)):
            raise ValueError("For transformed features, call pushes with the final estimator and the "
                             "transformed training and return DataFrames, labelled with their output features.")
        background = preprocessing.transform(X_train)
        row = preprocessing.transform(X_return)

    if hasattr(estimator, "coef_"):
        # Binary logistic coefficients explain classes_[1]; the other class has opposite log-odds.
        values, unit = shap.LinearExplainer(estimator, background).shap_values(row), "log-odds"
        if change_index == 0:
            values = -values
    else:
        values, unit = shap.TreeExplainer(estimator, background).shap_values(row), "score"
        if isinstance(values, list):
            values = values[change_index]
        else:
            values = values[..., change_index]
    table = pd.DataFrame({"feature": list(X_train.columns), "value": X_return.iloc[0].tolist(),
                          "push": [round(float(v), 3) for v in values[0]]})
    print(f"Pushes in {unit}, largest first. A push is evidence of what moved the score, never a finding.")
    return table.reindex(table["push"].abs().sort_values(ascending=False).index).reset_index(drop=True)

# COMMAND ----------
top = ranking.return_id.iat[0]
contributions = pushes(models[winner], X_train, X_new.loc[[top]])
groups = predictions[winner].assign(group=lambda r:r.return_id.map(hold.synthetic_group)).groupby("group").selected.agg(["sum","count","mean"])
units = "log-odds" if winner == "linear" else "score"
print(contributions.head(), groups)

# COMMAND ----------
# MAGIC %md
# MAGIC ## 6. Two tasks: trained model or prompting; the report and the exports
# MAGIC See CHALLENGE.md, outcome 6, and "What to submit and how it is checked".
# MAGIC For each task, write your choice, your reasons and who checks the output in SUBMISSION.md:
# MAGIC - the cover-sheet summary;
# MAGIC - letters about paying over time, each sent to one of three teams.
# MAGIC
# MAGIC Write SUBMISSION.md beside this notebook and the exports under `OUTPUTS`, at the root of your fork's Git folder.

# COMMAND ----------
dbutils.widgets.text("source_sha", "")
source_sha = dbutils.widgets.get("source_sha")
assert len(source_sha) == 40
def check_line(name, year, details):
    return f"|{name}|{year}|{details['n']}|{details['cutoff']:.17g}|{details['above']}|{details['equal']}|{details['flagged']}|"
check_rows = [check_line(n,2023,checks[n]) for n in models] + [check_line(winner,2024,checks["new"])]
candidate_rows = []
for n, row in records.iterrows():
    candidate_rows.append(f"|{n}|{ids[n]}|{row['metrics.accuracy']:.3%}|{int(row['metrics.tn'])}|{int(row['metrics.fp'])}|{int(row['metrics.fn'])}|{int(row['metrics.tp'])}|{row['metrics.precision']:.3%}|{row['metrics.recall']:.3%}|")
terms = {"wage_shift":"the size of the wage change since last year","deduction_share":"deductions as a share of income","withholding_gap":"the difference between tax and recorded withholding","withholding_missing":"whether the withholding amount was missing","prior_amendment":"the previous return’s amendment indicator"}
def influence(row):
    return f"{terms[row.feature]} moved it {'up' if row.push >= 0 else 'down'} by {abs(row.push):.3f} {units}"
g_lines = [f"Group {g}: {int(r['sum'])} of {int(r['count'])} selected ({r['mean']:.2%})." for g,r in groups.iterrows()]
comparison = "; ".join(f"{n} {'exceeded' if r['metrics.accuracy'] > baseline else 'did not exceed'} baseline by {abs(r['metrics.accuracy']-baseline)*100:.2f} percentage points" for n,r in records.iterrows())
report = f"""# Report to the Harbor examination group

## The group's result

A change records a completed examination that changed the return. Before filtering the closed-history extract contained {counts['change']} change, {counts['no change']} no change and {counts['open']} unresolved returns. Only the two resolved outcomes enter training or evaluation. The training majority was {majority}, which gives {baseline:.3%} accuracy on 2023.

## What the model learns from

The absolute difference between filed wages_amt and last year's wages_prior_year_amt measures earnings volatility. Deduction_amt divided by the absolute agi_amt (denominator floor $1) captures how large the claimed deduction is relative to filed income. Total_tax_amt minus withholding_amt reflects a filing-time payment gap. Missing withholding contributes zero to this calculation, with a separate missing indicator so a recorded zero is distinguishable. Prior_year_amended records an earlier correction known before this filing. All current amounts come from the filed return body.

Excluded as features: return_id (tie-breaking only), filer_zip (location), tax_year (split only), posted_adjustment_amt (written at closure), synthetic_group (audit only), exam_result (target only).

## Two candidates, from the record

Notebook section 4 reads back outputs/runs.csv. Linear uses standardized logistic regression; tree uses a depth-five decision tree with at least twelve cases per leaf. Each run records settings, split, seed, measure and final confusion statistics. At the capacity policy, {comparison}.

|Candidate|MLflow run|Accuracy|True no change|False alert|Missed change|True change|Precision|Recall|
|---|---|---:|---:|---:|---:|---:|---:|---:|
""" + "\n".join(candidate_rows) + f"""

## Which error costs more for this group, and the list

I give missed changes greater weight because each one leaves the tax as filed and counts against the annual report. An unnecessary letter and six examiner hours are still real costs, so I hold openings to the four-per-hundred budget. I use the full budget and choose {winner} by highest held-out recall, breaking model ties on precision and then preferring the simpler linear rule. Shortening this list cannot recover more changed returns. The score at the last available place is computed separately on each batch. Equal scores go by ascending return ID. The ordered 2024 export contains all {len(ranking)} returns and marks {ranking.selected.sum()} to review.

### Checks from the submitted notebook

Sections 1 and 4 generate these checks. The majority was learned on {','.join(map(str,sorted(train.tax_year.unique())))} ({len(train)} resolved returns) and evaluated on {','.join(map(str,sorted(hold.tax_year.unique())))} ({len(hold)} resolved returns).

|Candidate|Year|Eligible|Capacity score|Above|Equal|Flagged|
|---|---:|---:|---:|---:|---:|---:|
""" + "\n".join(check_rows) + f"""

## Why a return is on the list

For {top}, relative to the model reference, {influence(contributions.iloc[0])} and {influence(contributions.iloc[1])}. These are influences on review priority and an examiner decides whether to open the case.

## Groups A and B

{" ".join(g_lines)} The difference is {(groups['mean'].max()-groups['mean'].min())*100:.2f} percentage points. This measures unequal shares of review burden within eligible 2023 cases; the observed rates cannot establish why. Compare distributions of filing features and tied scores around the cut before attributing the difference to any particular input.

## Two tasks: trained model or prompting

### The cover-sheet summary

Start with a short structured prompt in an approved environment using only the minimum permitted, redacted case details. There are no rated summaries to train or validate a custom model on. A prompt is inexpensive to prototype, with per-case inference and examiner review costs. An invented fact could influence an examination, so the examiner checks each claim against the case file and signs off before filing the summary.

### Letters about paying over time, sent to one of three teams

Train a three-class text classifier on the 6,000 letters labelled by destination, retaining a holdout to measure errors for each team. Strip identifiers and handle text only in the approved environment. Training and checking labels cost staff time up front; at 40 letters per week a small classifier can route them cheaply without a fresh generative call each time. Wrong routing delays a taxpayer response. Mail-room staff verify suggested destinations initially, take low-confidence cases manually, and inspect a sample of other routes for drift.

## Files and limits

Source commit {source_sha}. Chosen MLflow run {ids[winner]}. Use section 4's outputs/runs.csv, outputs/holdout_predictions.csv and outputs/new_returns_list.csv. Execute this notebook top to bottom on Databricks serverless environment 3, supplying the source_sha parameter. Start with empty outputs and a separate experiment via experiment_name. Input versions in training.to6_challenge4_inputs: closed_returns 32, new_returns 13. Inputs ordered by return_id, seed 41, descending score then ascending ID. Python {platform.python_version()}, Spark {spark.version}, NumPy {np.__version__}, pandas {pd.__version__}, scikit-learn {sklearn.__version__}, SHAP {shap.__version__}, MLflow {mlflow.__version__}. Match reruns by candidate name; fresh IDs will differ. No 2024 outcomes are available to check, and previously examined cases may differ from returns never opened.
"""
(TASK_ROOT / "SUBMISSION.md").write_text(report, encoding="utf-8")
print({"chosen":winner,"run_ids":ids,"flags":int(ranking.selected.sum())})
