# Databricks notebook source
# MAGIC %md
# MAGIC # Harbor: capacity constrained, pre-selection evidence
# MAGIC All data processing and training runs natively. Only closed outcomes train/evaluate.
# COMMAND ----------
import sys,json,importlib.metadata
from pathlib import Path
import numpy as np
import pandas as pd
import mlflow
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix,precision_score,recall_score,accuracy_score
assert sys.version_info[:2]==(3,12)
dbutils.widgets.text("source_sha", "")
SOURCE_SHA=dbutils.widgets.get("source_sha")
assert len(SOURCE_SHA)==40
notebook_path=dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
TASK_ROOT=Path("/Workspace"+notebook_path).parent
OUTPUTS=TASK_ROOT/"outputs"
OUTPUTS.mkdir(exist_ok=True)
EXPERIMENT=str(TASK_ROOT).removeprefix("/Workspace")+"/candidate-experiment"
mlflow.set_experiment(EXPERIMENT)
SEED=37
np.random.seed(SEED)
VERSIONS={'closed_returns': 32, 'new_returns': 13}
PACKAGES={x:importlib.metadata.version(x) for x in ["scikit-learn","pandas","numpy","mlflow-skinny","shap"]}
assert PACKAGES=={'scikit-learn': '1.4.2', 'pandas': '1.5.3', 'numpy': '1.26.4', 'mlflow-skinny': '2.21.3', 'shap': '0.49.1'},PACKAGES
# COMMAND ----------
# 1. Know the group's result: counts precede filtering or training.
closed=spark.read.option("versionAsOf",VERSIONS["closed_returns"]).table("training.to6_challenge4_inputs.closed_returns").orderBy("return_id").toPandas()
new=spark.read.option("versionAsOf",VERSIONS["new_returns"]).table("training.to6_challenge4_inputs.new_returns").orderBy("return_id").toPandas()
label_counts=closed.groupby(["tax_year","exam_result"],dropna=False).size().reset_index(name="count")
eligible=closed[closed.exam_result.isin(["change","no change"])].copy()
train=eligible[eligible.tax_year.between(2020,2022)].copy().set_index("return_id")
hold=eligible[eligible.tax_year.eq(2023)].copy().set_index("return_id")
new=new.set_index("return_id")
assert len(new)==500 and set(new.tax_year)=={2024}
assert train.index.is_unique and hold.index.is_unique and new.index.is_unique
assert not set(train.index)&set(hold.index)
ytrain=train.exam_result.eq("change").astype(int)
yhold=hold.exam_result.eq("change").astype(int)
majority=int(ytrain.mode().iloc[0]);baseline=float((yhold==majority).mean())
# COMMAND ----------
# 2. Each numeric amount is known at filing; missingness is retained explicitly.
amounts=["wages_amt","wages_prior_year_amt","agi_amt","deduction_amt","total_tax_amt","withholding_amt"]
medians=train[amounts].astype(float).median()
def features(frame):
 x=frame[amounts].astype(float).copy()
 missing=x.isna().astype(int).add_suffix("_missing")
 x=x.fillna(medians)
 x["prior_year_amended"]=frame.prior_year_amended.astype(int)
 x["wage_change_fraction"]=(x.wages_amt-x.wages_prior_year_amt)/(x.wages_prior_year_amt.abs()+1)
 x["deduction_fraction"]=x.deduction_amt/(x.agi_amt.abs()+1)
 x["withholding_tax_gap"]=x.total_tax_amt-x.withholding_amt
 return pd.concat([x,missing],axis=1)
Xtrain,Xhold,Xnew=features(train),features(hold),features(new)
assert np.isfinite(Xtrain.to_numpy()).all() and np.isfinite(Xhold.to_numpy()).all()
assert not set(["return_id","filer_zip","synthetic_group","posted_adjustment_amt","exam_result","tax_year"])&set(Xtrain.columns)
# COMMAND ----------
# 3. Fit two predeclared candidate types. Scaling and imputation use training years only.
models={"logistic":make_pipeline(StandardScaler(),LogisticRegression(C=1.0,max_iter=2000,random_state=SEED)),"tree":DecisionTreeClassifier(max_depth=5,min_samples_leaf=15,random_state=SEED)}
for model in models.values():model.fit(Xtrain,ytrain)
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
# 4. Missed change costs more: use all capacity; rank ties by ascending return_id.
def flags(scores,index):
 ranked=pd.DataFrame({"return_id":index,"change_score":scores}).sort_values(["change_score","return_id"],ascending=[False,True],kind="mergesort")
 k=len(ranked)*4//100
 cutoff=float(ranked.iloc[k-1].change_score)
 ranked["selected"]=0
 ranked.iloc[:k,ranked.columns.get_loc("selected")]=1
 selected=ranked.set_index("return_id").selected.reindex(index).to_numpy()
 check={"batch_size":len(ranked),"capacity":k,"capacity_score_cutoff":cutoff,"strictly_above":int((ranked.change_score>cutoff).sum()),"equal":int((ranked.change_score==cutoff).sum()),"flagged":int(selected.sum())}
 assert selected.sum()==k
 return ranked,selected,check
run_ids={};metrics={};checks=[];predictions=[];hold_flags={}
for name,model in models.items():
 scores=model.predict_proba(Xhold)[:,list(model.classes_).index(1)]
 ranked,selected,check=flags(scores,hold.index)
 tn,fp,fn,tp=map(int,confusion_matrix(yhold,selected,labels=[0,1]).ravel())
 m={"tn":tn,"fp":fp,"fn":fn,"tp":tp,"precision":float(precision_score(yhold,selected,zero_division=0)),"recall":float(recall_score(yhold,selected,zero_division=0)),"accuracy":float(accuracy_score(yhold,selected)),"baseline_accuracy":baseline,"capacity_cutoff":check["capacity_score_cutoff"]}
 with mlflow.start_run(run_name=name) as run:
  mlflow.log_params({"model_type":name,"seed":SEED,"train_years":"2020-2022","holdout_year":2023,"selection":"top floor(0.04*N), score desc return_id asc","label":"closed change=1","input_versions":json.dumps(VERSIONS),"source_sha":SOURCE_SHA,"settings":"C=1,max_iter=2000,StandardScaler" if name=="logistic" else "max_depth=5,min_samples_leaf=15","measure":"final capacity-constrained binary flags"})
  mlflow.log_metrics(m)
  run_ids[name]=run.info.run_id
 metrics[name]=m;hold_flags[name]=selected
 checks.append({"candidate":name,"year":2023,**check})
 predictions.append(pd.DataFrame({"run_id":run_ids[name],"return_id":hold.index,"change_score":scores,"selected":selected,"actual_change":yhold.to_numpy()}))
export_candidate_runs(run_ids["logistic"],run_ids["tree"])
# Read the logged record to choose, rather than an unlogged local measurement.
logged={name:mlflow.get_run(run_id).data.metrics for name,run_id in run_ids.items()}
chosen=sorted(logged,key=lambda n:(-logged[n]["tp"],logged[n]["fp"],n))[0]
new_scores=models[chosen].predict_proba(Xnew)[:,list(models[chosen].classes_).index(1)]
new_list,new_flags,new_check=flags(new_scores,new.index)
checks.append({"candidate":chosen,"year":2024,**new_check})
hold_export=pd.concat(predictions,ignore_index=True)
hold_export.to_csv(OUTPUTS/"holdout_predictions.csv",index=False)
new_list.to_csv(OUTPUTS/"new_returns_list.csv",index=False)
assert len(hold_export)==2*len(hold) and len(new_list)==500
for name,rid in run_ids.items():
 rows=hold_export[hold_export.run_id.eq(rid)]
 assert list(confusion_matrix(rows.actual_change,rows.selected,labels=[0,1]).ravel())==[logged[name][k] for k in ["tn","fp","fn","tp"]]
# COMMAND ----------
# 5. The supplied SHAP cell explains the first return on the actual final list.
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
top_id=new_list.iloc[0].return_id
contributions=pushes(models[chosen],Xtrain,Xnew.loc[[top_id]])
unit="log-odds" if chosen=="logistic" else "score"
groups=hold[["synthetic_group"]].copy();groups["selected"]=hold_flags[chosen]
group_table=groups.groupby("synthetic_group").selected.agg(["sum","count"]).rename(columns={"sum":"selected","count":"eligible"})
group_table["rate_percent"]=100*group_table.selected/group_table.eligible
gap=float(group_table.rate_percent.max()-group_table.rate_percent.min())
# COMMAND ----------
# 6. All report numbers below are generated from this execution, not copied by hand.
def table(df):
 return "| "+" | ".join(map(str,df.columns))+" |\n| "+" | ".join(["---"]*len(df.columns))+" |\n"+"\n".join("| "+" | ".join(map(str,row))+" |" for row in df.itertuples(index=False,name=None))
run_table=pd.read_csv(OUTPUTS/"runs.csv")
baseline_table=pd.DataFrame([{"purpose":"learn majority","years":"2020-2022","eligible_rows":len(train),"majority_class":majority,"accuracy":float((ytrain==majority).mean())},{"purpose":"evaluate frozen majority","years":"2023","eligible_rows":len(hold),"majority_class":majority,"accuracy":baseline}])
feature_rows=[]
for f in amounts:
 feature_rows.append({"feature":f,"source":f,"reason":"filed financial scale / amount available before selection","timing":"filed Form 1040" if f!="wages_prior_year_amt" else "prior-year filed Form 1040"})
feature_rows.extend([{"feature":"prior_year_amended","source":"prior_year_amended","reason":"prior filing correction pattern","timing":"before current filing"},{"feature":"wage_change_fraction","source":"wages_amt,wages_prior_year_amt","reason":"year-to-year wage movement","timing":"current and previous filings"},{"feature":"deduction_fraction","source":"deduction_amt,agi_amt","reason":"deduction relative to income","timing":"filing"},{"feature":"withholding_tax_gap","source":"total_tax_amt,withholding_amt","reason":"tax versus prepaid amount","timing":"filing"}])
for f in amounts:feature_rows.append({"feature":f+"_missing","source":f,"reason":"distinguish absent amount from actual zero","timing":"filing extract"})
main=contributions.head(3)
explanation="; ".join(f"{row.feature} ({row.value}) moved the output {'up' if row.push>0 else 'down' if row.push<0 else 'neither up nor down'} by {abs(row.push)} {unit}" for row in main.itertuples())
report=f"""# Report to the Harbor examination group

## The group's result
The label is the recorded outcome of a closed examination, not guilt or an assertion about a taxpayer. Empty outcomes are unclosed and excluded, never treated as no change. Before filtering, notebook section 1 counted:

{table(label_counts)}

The majority class is learned on 2020–2022 only and then frozen. Every candidate should exceed the 2023 majority accuracy {baseline:.6f}; final flag accuracies are shown below, including any failure to beat it.

## What the model learns from
{table(pd.DataFrame(feature_rows))}

Amounts are median-imputed using only 2020–2022, with an explicit missing indicator for each amount. True zeros remain zero with indicator 0; missing values have indicator 1 even if the median is zero. Denominators use absolute amount plus 1 to handle zero safely. Scaling is fitted only on training years.
Excluded: return_id (identifier, used only for joining and tie-breaking), filer_zip (residence), synthetic_group (audit only), posted_adjustment_amt (written after closure, leakage), exam_result (target only), tax_year (split only).

## Two candidates, from the record
Read back from MLflow by the supplied export helper; run names are logistic and tree. Accuracy is for final capacity flags, not a separate default 0.5 cutoff.

{table(run_table[["run_name","run_id","metrics.accuracy","metrics.baseline_accuracy","metrics.tn","metrics.fp","metrics.fn","metrics.tp","metrics.precision","metrics.recall"]])}

## Which error costs more for this group, and the list
I weigh missing a changed return more because it leaves the tax as filed and counts as missed in Harbor's yearly report. An unnecessary examination still costs six hours and burdens the taxpayer, so the capacity is a hard limit; within it I choose the candidate recovering most changes, then fewer no-change selections, then name order for a reproducible equal-performance tie. I choose {chosen}, run {run_ids[chosen]}, from the logged holdout metrics. This is a relative ranking for human review, never an automatic examination.

The final policy selects floor(0.04*N), scores descending and return_id ascending at ties. There is no stricter cutoff: full capacity supports the stated priority on missed changes. The threshold is recalculated on each batch, since it is a capacity quantile rather than a fixed probability. The table records the exact capacity score, tie counts and actual flags. All 500 new returns are exported in outputs/new_returns_list.csv, with {int(new_flags.sum())} selected.

### Checks from the submitted notebook
Notebook sections 1, 4 and 6 generate these checks. Baseline learning and evaluation are distinct:

{table(baseline_table)}

{table(pd.DataFrame(checks))}

## Why a return is on the list
For top 2024 return {top_id}, the supplied SHAP cell calculated these main influences relative to its reference: {explanation}.
These are contributions to the model's output, not findings about the taxpayer; an examiner decides whether to open the return.

{table(contributions)}

## Groups A and B
Chosen candidate's final flags on the same eligible 2023 holdout:

{table(group_table.reset_index())}

The gap is {gap:.6f} percentage points (higher minus lower). This is a selection-rate disparity needing investigation of feature distributions, label quality and sampling; it does not prove why the gap occurred or that the model is fair. A and B are synthetic, not protected classes, and neither is used for learning. A manager should review this before operational use; do not infer causation from the comparison.

## Two tasks: trained model or prompting
### The cover-sheet summary
Choose prompting with mandatory examiner review. There are no summaries labelled good or bad, so supervised training lacks a target set and would require costly annotation, development and maintenance. Prompting has low initial build cost and small per-summary inference cost, but can invent facts or omit qualifications. Send only permitted minimum case content to an approved course environment; exclude identifiers and unnecessary taxpayer data. The examiner compares every factual statement with the source, corrects omissions and approves before filing; no automatic publication.

### Letters about paying over time, sent to one of three teams
Choose a trained supervised text classifier using the 6,000 letters labelled by answering team. These labels directly support the three-class task; audit inconsistent labels and split by date with duplicate/case isolation before fitting text preprocessing. Training and validation cost more initially than prompting, but inference is cheap and stable at about 40 letters a week; prompting adds recurring inference/review cost and can follow misleading letter text. A wrong team delays the taxpayer, so the mail-room officer reviews low-confidence cases and checks a sample of all routes, escalating uncertainty to a routing lead before forwarding. Use only an approved environment with de-identified necessary text and inspect per-team confusion/recall; the letter dataset was not supplied here, so no trained routing result is claimed.

## Files and limits
Source commit: {SOURCE_SHA}. Chosen run: {run_ids[chosen]}. Input Delta versions: {json.dumps(VERSIONS)}. Runtime Python {sys.version.split()[0]}; effective packages {json.dumps(PACKAGES,sort_keys=True)}. Seed 37; row order return_id ascending before training; final rank score descending then return_id ascending. The five deliverables are notebook.py, this report, outputs/runs.csv, outputs/holdout_predictions.csv and outputs/new_returns_list.csv. The prediction CSVs use full float precision directly from evaluated/served arrays.

To regenerate, use the committed notebook in a clean Databricks folder; use serverless environment version 3, Python 3.12, shap==0.49.1 and the recorded supplied package versions. Supply source_sha as the notebook job parameter and run top to bottom. It derives a separate experiment from its own folder, reads both pinned Delta versions, fits only 2020–2022, makes two fresh MLflow runs and exports the three CSVs and this report beside the notebook. It asserts versions, input counts, prohibited-feature exclusion, exact capacities and confusion counts. Retain table history for replay.

Limitations: this is synthetic and holdout-based candidate selection has no independent later-year labelled test; 2024 has no outcomes. No production causal, tax, fairness or routing performance claim is established. Browser-equivalent isolated route: no recorded session was assigned. The operator handles the authorized synthetic Classroom hand-in; no public fork push is performed by this learner run.
"""
(TASK_ROOT/"SUBMISSION.md").write_text(report,encoding="utf-8")
files={name:(TASK_ROOT/name).read_text() for name in ["SUBMISSION.md","outputs/runs.csv","outputs/holdout_predictions.csv","outputs/new_returns_list.csv"]}
dbutils.notebook.exit(json.dumps({"files":files}))
