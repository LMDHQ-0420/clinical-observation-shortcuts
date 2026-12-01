"""冻结模型在匹配对和入院情境中的配对评价。"""
from __future__ import annotations
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from src.data.feature_groups import PREDICTOR_SETS
from src.exp1.collect import read_group
from src.exp1.trainer import MODELS,TASKS,WINDOWS,SEEDS,atomic_csv
from src.formal.statistics import assess,crgd_metrics,paired_interval
from src.exp2.task_balance import build as build_task_balance


def _one_config(args):
    root, data_root, protocol, task, model, window_h, seed, selected, balance = args
    metric_rows, contrast_rows, context_rows = [], [], []
    frames={};manifests={}
    for predictor_set in PREDICTOR_SETS:
        manifest,frame=read_group(root,task,model,window_h,seed,"first_measurements",predictor_set)
        frames[predictor_set]=frame;manifests[predictor_set]=manifest
    base=frames["full_model"]
    for frame in frames.values():
        if not np.array_equal(frame.stay_id,base.stay_id) or not np.array_equal(frame.y_true,base.y_true):
            raise ValueError("匹配评价输入组未对齐")
    high=selected[["pair_index","high_stay_id"]].rename(columns={"high_stay_id":"stay_id"});high["arm"]="high"
    low=selected[["pair_index","low_stay_id"]].rename(columns={"low_stay_id":"stay_id"});low["arm"]="low"
    chosen=pd.concat([high,low],ignore_index=True)
    joined=chosen.merge(base[["stay_id","subject_id","y_true"]],on="stay_id",how="left",validate="one_to_one")
    complete=joined.groupby("pair_index").y_true.count()
    kept=set(complete[complete.eq(2)].index)
    joined=joined.loc[joined.pair_index.isin(kept)].copy()
    qualified=bool(balance['balance_pass'])
    if joined.empty and qualified:
        raise ValueError("平衡标记通过但任务匹配对为空")
    if joined.duplicated(["pair_index","arm"]).any():
        raise ValueError("匹配对重复")
    y=joined.y_true.to_numpy(dtype=int)
    metrics,probabilities={},{}
    for predictor_set,frame in frames.items():
        aligned=joined[["stay_id"]].merge(frame[["stay_id","probability"]],on="stay_id",validate="one_to_one")
        probability=aligned.probability.to_numpy()
        probabilities[predictor_set]=probability
        met=assess(y,probability)
        if not qualified:
            met.update(auroc=np.nan,brier=np.nan,evaluable=False,
                       unevaluable_reason='final_balance_or_pair_count')
        metrics[predictor_set]=met
        metric_rows.append({"analysis_id":protocol["analysis_id"],"task":task,"model":model,
                            "window_h":window_h,"seed":seed,"predictor_set":predictor_set,
                            "state_representation":"first_measurements",
                            "fit_id":manifests[predictor_set]['fit_id'],
                            "evaluation_id":manifests[predictor_set]['evaluation_id'],
                            "cohort_id":manifests[predictor_set]['cohort_id'],
                            "split_id":manifests[predictor_set]['split_id'],
                            "endpoint_version":manifests[predictor_set]['endpoint_version'],
                            "n_pairs":len(kept),"balance_pass":qualified,
                            "max_abs_smd_final":balance['max_abs_smd_final'],
                            "n_unmatched":len(selected)-len(kept),"matching_source":"train-only OII and state propensity; test-only pairing",
                            **met})
    requested=protocol['primary_patient_bootstrap'] if task in ('icu_mortality','inhosp_mortality') and model in ('lr','lgbm') and window_h==24 else 0
    ci=paired_interval(y,probabilities,requested if qualified else 0,
                       f"matched/{task}/{model}/{window_h}/{seed}",joined.pair_index.to_numpy())
    if not qualified:
        ci["bootstrap_requested"]=requested
    contrast_rows.append({"analysis_id":protocol["analysis_id"],"task":task,"model":model,
                          "window_h":window_h,"seed":seed,
                          "evaluation_id":manifests['full_model']['evaluation_id'],
                          "cohort_id":manifests['full_model']['cohort_id'],
                          "split_id":manifests['full_model']['split_id'],
                          "endpoint_version":manifests['full_model']['endpoint_version'],
                          **{f'fit_id_{name}':manifest['fit_id'] for name,manifest in manifests.items()},
                          "n_pairs":len(kept),"balance_pass":qualified,
                          "max_abs_smd_final":balance['max_abs_smd_final'],
                          "n":len(joined),"n_positive":int(y.sum()),"n_negative":int(len(y)-y.sum()),
                          **crgd_metrics(metrics),**ci})
    cohort=pd.read_parquet(data_root/f"mimic_iv_{window_h}h.parquet",columns=["stay_id","admission_source"])
    context=base.merge(cohort,on="stay_id",validate="one_to_one")
    for source,part in context.groupby("admission_source"):
        ix=part.index.to_numpy()
        yy=part.y_true.to_numpy(dtype=int)
        mets={name:assess(yy,frame.loc[ix,"probability"].to_numpy()) for name,frame in frames.items()}
        context_rows.append({"analysis_id":protocol["analysis_id"],"task":task,"model":model,
                             "window_h":window_h,"seed":seed,"admission_source":source,
                             "n":len(yy),"n_positive":int(yy.sum()),"n_negative":int(len(yy)-yy.sum()),
                             "evaluable":mets["full_model"]["evaluable"],
                             "unevaluable_reason":mets["full_model"]["unevaluable_reason"],
                             **crgd_metrics(mets)})
    return metric_rows, contrast_rows, context_rows


def collect(root: Path, data_root: Path, protocol: dict, workers: int = 8):
    balances=build_task_balance(root,data_root)
    pairs=pd.read_csv(root/'exp2/matched_task_pairs.csv.gz')
    by_balance={(r.task,int(r.window_h),int(r.seed)):r.to_dict() for _,r in balances.iterrows()}
    selected_by_key={(task,window_h,seed):pairs.loc[pairs.task.eq(task)&pairs.window_h.eq(window_h)&pairs.seed.eq(seed)]
                     for task,window_h,seed in itertools.product(TASKS,WINDOWS,SEEDS)}
    jobs=[(root,data_root,protocol,*key,
           selected_by_key[(key[0],key[2],key[3])],by_balance[(key[0],key[2],key[3])])
          for key in itertools.product(TASKS,MODELS,WINDOWS,SEEDS)]
    metric_rows,contrast_rows,context_rows=[],[],[]
    if workers==1:
        results=map(_one_config,jobs)
        for metrics,contrasts,contexts in results:
            metric_rows.extend(metrics)
            contrast_rows.extend(contrasts)
            context_rows.extend(contexts)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for done,(metrics,contrasts,contexts) in enumerate(pool.map(_one_config,jobs),1):
                metric_rows.extend(metrics)
                contrast_rows.extend(contrasts)
                context_rows.extend(contexts)
                if done%25==0 or done==len(jobs):
                    print('exp2 matched collected',done,'of',len(jobs),flush=True)
    out=root/"exp2"
    atomic_csv(out/"matched_metrics.csv.gz",pd.DataFrame(metric_rows))
    atomic_csv(out/"matched_contrasts.csv.gz",pd.DataFrame(contrast_rows))
    atomic_csv(out/"context_metrics.csv.gz",pd.DataFrame(context_rows))
    return len(metric_rows),len(contrast_rows),len(context_rows)
