"""四年龄组内部、外部汇集和逐医院配对增益。"""
from __future__ import annotations
import itertools
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from src.data.feature_groups import PREDICTOR_SETS
from src.exp1.collect import read_group
from src.exp1.trainer import MODELS,TASKS,WINDOWS,SEEDS,atomic_csv
from src.exp5.external_validation import read_external
from src.formal.statistics import assess,gains

AGE_GROUPS = ("<45", "45-64", "65-80", ">80")


def _bootstrap_auc(y, scores):
    n_pos=int(y.sum());n_neg=len(y)-n_pos
    if n_pos==0 or n_neg==0:
        return np.nan
    ranks=rankdata(scores,method='average')
    return float((ranks[y.astype(bool)].sum()-n_pos*(n_pos+1)/2)/(n_pos*n_neg))


def _age_gap_draws(reference, frames, young_ix, old_ix, count, identity):
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8],'big'))
    y=reference.y_true.to_numpy(dtype=int)
    a=frames['clinical_state_treatment'].probability.to_numpy(dtype=float)
    b=frames['full_model'].probability.to_numpy(dtype=float)
    values=np.full(count,np.nan)
    for i in range(count):
        young=rng.choice(young_ix,len(young_ix),replace=True)
        old=rng.choice(old_ix,len(old_ix),replace=True)
        if len(np.unique(y[young]))<2 or len(np.unique(y[old]))<2:
            continue
        values[i]=(_bootstrap_auc(y[old],b[old])-_bootstrap_auc(y[old],a[old])
                   -_bootstrap_auc(y[young],b[young])+_bootstrap_auc(y[young],a[young]))
    return values


def age_label(values):
    return pd.cut(values, bins=[-np.inf,45,65,81,np.inf], labels=AGE_GROUPS, right=False)


def _one_config(args):
    root,protocol,task,model,window_h,seed=args
    metrics, contrasts, eligibility = [], [], []
    gap_draws={}
    for dataset, reader in (("mimic_iv",read_group),("eicu",read_external)):
        frames, manifests = {}, {}
        for predictor_set in PREDICTOR_SETS:
            manifest, frame = reader(root,task,model,window_h,seed,predictor_set) if dataset == "eicu" else reader(root,task,model,window_h,seed,"first_measurements",predictor_set)
            frames[predictor_set],manifests[predictor_set]=frame,manifest
        reference=frames["full_model"].copy()
        probabilities={name:frame.probability.to_numpy(dtype=float) for name,frame in frames.items()}
        for name,frame in frames.items():
            if not frame.index.equals(reference.index) or not np.array_equal(frame.stay_id,reference.stay_id) or not np.array_equal(frame.y_true,reference.y_true):
                raise ValueError("年龄分析输入组不成对")
        reference["age_group"]=age_label(reference.age)
        sets=(("internal",np.nan,reference),) if dataset=="mimic_iv" else (("external_pooled",np.nan,reference),*[("external_hospital",hospital,part) for hospital,part in reference.groupby("hospital_id",dropna=False)])
        for environment,hospital_id,part in sets:
            strata={}
            for age_group,subset in part.groupby("age_group",observed=True):
                ix=subset.index.to_numpy()
                y=subset.y_true.to_numpy(dtype=int)
                n_pos,n_neg=int(y.sum()),int(len(y)-y.sum())
                status={"n":len(y),"n_positive":n_pos,"n_negative":n_neg,
                        "eligible":len(y)>=20 and n_pos>=5 and n_neg>=5,
                        "evaluable":n_pos>0 and n_neg>0}
                eligibility.append({"task":task,"model":model,"window_h":window_h,"seed":seed,
                                    "environment":environment,"hospital_id":hospital_id,
                                    "age_group":str(age_group),**status})
                met={name:assess(y,score[ix]) for name,score in probabilities.items()}
                g=gains(met)
                row={"analysis_id":protocol["analysis_id"],"task":task,"model":model,
                     "window_h":window_h,"seed":seed,"environment":environment,
                     "hospital_id":hospital_id,"age_group":str(age_group),
                     "endpoint_version":protocol["endpoint_version"],
                     "evaluation_id":manifests["full_model"]["evaluation_id"],
                     "cohort_id":manifests["full_model"]["cohort_id"],
                     **{f'fit_id_{name}':source['fit_id'] for name,source in manifests.items()},
                     **status,**{f"auroc_{name}":value["auroc"] for name,value in met.items()},**g}
                metrics.append(row)
                strata[str(age_group)]=row
            if all(group in strata and strata[group]["eligible"] for group in ("<45",">80")):
                young_ix=part.loc[part.age_group.eq('<45')].index.to_numpy()
                old_ix=part.loc[part.age_group.eq('>80')].index.to_numpy()
                key=(task,model,window_h,seed,environment,
                     'pooled' if pd.isna(hospital_id) else hospital_id)
                samples=_age_gap_draws(reference,frames,young_ix,old_ix,
                                        protocol['n_bootstrap'],f'age/{key}')
                gap_draws[key]=samples
                finite=samples[np.isfinite(samples)]
                interval={'bootstrap_unit':'patient_within_age_stratum',
                          'bootstrap_requested':protocol['n_bootstrap'],
                          'bootstrap_valid':len(finite),
                          'age_gap_observation_gain_ci_low':float(np.quantile(finite,.025)) if len(finite) else np.nan,
                          'age_gap_observation_gain_ci_high':float(np.quantile(finite,.975)) if len(finite) else np.nan}
                contrasts.append({"analysis_id":protocol["analysis_id"],"task":task,"model":model,
                                  "window_h":window_h,"seed":seed,"environment":environment,
                                  "hospital_id":hospital_id,
                                  "evaluation_id":manifests["full_model"]["evaluation_id"],
                                  "cohort_id":manifests["full_model"]["cohort_id"],
                                  "fit_id_full_model":manifests["full_model"]["fit_id"],
                                  "fit_id_clinical_state_treatment":manifests["clinical_state_treatment"]["fit_id"],
                                  "age_gap_observation_gain":strata[">80"]["observation_gain"]-strata["<45"]["observation_gain"],
                                  "n_young":strata["<45"]["n"],"n_old":strata[">80"]["n"],
                                  "positive_young":strata["<45"]["n_positive"],
                                  "positive_old":strata[">80"]["n_positive"],**interval})
    return metrics,contrasts,eligibility,gap_draws


def collect(root: Path, protocol: dict, workers: int = 8):
    metrics, contrasts, eligibility = [], [], []
    gap_draws={}
    jobs=[(root,protocol,*key) for key in itertools.product(TASKS,MODELS,WINDOWS,SEEDS)]
    if workers==1:
        results=map(_one_config,jobs)
        for part_metrics,part_contrasts,part_eligibility,part_draws in results:
            metrics.extend(part_metrics)
            contrasts.extend(part_contrasts)
            eligibility.extend(part_eligibility)
            gap_draws.update(part_draws)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for done,(part_metrics,part_contrasts,part_eligibility,part_draws) in enumerate(pool.map(_one_config,jobs),1):
                metrics.extend(part_metrics)
                contrasts.extend(part_contrasts)
                eligibility.extend(part_eligibility)
                gap_draws.update(part_draws)
                if done%25==0 or done==len(jobs):
                    print('exp4 collected',done,'of',len(jobs),flush=True)
    out=root/"exp4"
    metric_table=pd.DataFrame(metrics)
    contrast_table=pd.DataFrame(contrasts)
    atomic_csv(out/"age_metrics.csv.gz",metric_table)
    atomic_csv(out/"age_contrasts.csv.gz",contrast_table)
    pd.DataFrame(eligibility).to_csv(out/"age_eligibility.csv",index=False)
    internal=contrast_table.loc[contrast_table.environment.eq("internal"),["task","model","window_h","seed","age_gap_observation_gain"]].rename(columns={"age_gap_observation_gain":"internal_age_gap"})
    external=contrast_table.loc[contrast_table.environment.ne("internal")].merge(internal,on=["task","model","window_h","seed"],validate="many_to_one")
    external["age_gap_transfer_change"]=external.age_gap_observation_gain-external.internal_age_gap
    transfer_intervals=[]
    for row in external.itertuples(index=False):
        common=(row.task,row.model,row.window_h,row.seed)
        external_key=(*common,row.environment,'pooled' if pd.isna(row.hospital_id) else row.hospital_id)
        internal_key=(*common,'internal','pooled')
        draws=gap_draws[external_key]-gap_draws[internal_key]
        finite=draws[np.isfinite(draws)]
        transfer_intervals.append((len(finite),
            float(np.quantile(finite,.025)) if len(finite) else np.nan,
            float(np.quantile(finite,.975)) if len(finite) else np.nan))
    external['bootstrap_valid']=[row[0] for row in transfer_intervals]
    external['age_gap_transfer_change_ci_low']=[row[1] for row in transfer_intervals]
    external['age_gap_transfer_change_ci_high']=[row[2] for row in transfer_intervals]
    atomic_csv(out/"age_transfer_contrasts.csv.gz",external)
    age_summary=contrast_table.groupby(['task','model','window_h','environment','hospital_id'],
                                       dropna=False,as_index=False).agg(
        n_seeds=('seed','nunique'),age_gap_observation_gain=('age_gap_observation_gain','mean'))
    age_summary.insert(0,'analysis_id',protocol['analysis_id'])
    age_summary['complete_config']=age_summary.n_seeds.eq(len(SEEDS))
    atomic_csv(out/'age_gap_summary.csv.gz',age_summary)
    transfer_summary=external.groupby(['task','model','window_h','environment','hospital_id'],
                                      dropna=False,as_index=False).agg(
        n_seeds=('seed','nunique'),age_gap_transfer_change=('age_gap_transfer_change','mean'))
    transfer_summary.insert(0,'analysis_id',protocol['analysis_id'])
    transfer_summary['complete_config']=transfer_summary.n_seeds.eq(len(SEEDS))
    atomic_csv(out/'age_transfer_summary.csv.gz',transfer_summary)
    return len(metric_table),len(contrast_table),len(external)
