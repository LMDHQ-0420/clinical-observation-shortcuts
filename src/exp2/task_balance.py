"""Audit and, if needed, rematch the final task-evaluable test population."""
from __future__ import annotations
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.exp1.trainer import TASKS,WINDOWS,SEEDS,atomic_csv
from src.exp2.matching import BALANCE,smd,pair
from src.formal.identity import canonical_hash


def _diagnostic(frame:pd.DataFrame, selected_ids:set[int]|None):
    selected=frame if selected_ids is None else frame.loc[frame.stay_id.isin(selected_ids)]
    rows=smd(selected)
    scores=[abs(x['smd']) for x in rows if np.isfinite(x['smd'])]
    unassessable=len(rows)-len(scores)
    maximum=max(scores) if scores and not unassessable else np.inf
    return rows,maximum,unassessable


def build(root:Path,data_root:Path):
    source=root/'exp2'
    base=pd.read_csv(source/'matched_pairs.csv.gz')
    side=pd.read_csv(source/'matching_side.csv.gz')
    protocols=pd.read_json(source/'matching_protocol.json')
    protocol_by_key={(int(x.window_h),int(x.seed)):x.to_dict() for _,x in protocols.iterrows()}
    records,details,task_pairs=[],[],[]
    for window,seed in itertools.product(WINDOWS,SEEDS):
        frame=side.loc[side.window_h.eq(window)&side.seed.eq(seed)].copy()
        frame['high_oii']=frame.high_oii.astype(bool)
        original=base.loc[base.window_h.eq(window)&base.seed.eq(seed)].copy()
        orig_ids=set(original.high_stay_id)|set(original.low_stay_id)
        before,_,_=_diagnostic(frame,None)
        after,_,_=_diagnostic(frame,orig_ids)
        proto=protocol_by_key[(window,seed)]
        rules=canonical_hash({k:proto[k] for k in ('threshold_train_median','oii_features',
            'caliper_sd','age_limit_years','train_logit_sd','train_median','train_scale',
            'training_quantile_clip_1_99')})
        cohort=pd.read_parquet(data_root/f'mimic_iv_{window}h.parquet',columns=['stay_id',*TASKS])
        labels=cohort.set_index('stay_id')
        for task in TASKS:
            known_ids=set(labels.index[labels[task].notna()])
            eligible=frame.loc[frame.stay_id.isin(known_ids)].copy()
            retained=original.loc[original.high_stay_id.isin(known_ids)&original.low_stay_id.isin(known_ids)].copy()
            n_label_retained_base_pairs=len(retained)
            retained_ids=set(retained.high_stay_id)|set(retained.low_stay_id)
            final,maximum,missing=_diagnostic(eligible,retained_ids)
            rematched=False
            if maximum>0.1 or missing or len(retained)<100:
                rematched=True
                retained=pair(eligible,float(proto['caliper_sd']),float(proto['age_limit_years']),
                    float(proto['train_logit_sd']),np.asarray(proto['train_median'],dtype=float),
                    np.asarray(proto['train_scale'],dtype=float))
                retained_ids=set(retained.high_stay_id)|set(retained.low_stay_id) if len(retained) else set()
                final,maximum,missing=_diagnostic(eligible,retained_ids)
            passed=bool(len(retained)>=100 and maximum<=0.1 and missing==0)
            if len(retained):
                ids=list(retained.high_stay_id)+list(retained.low_stay_id)
                events=int(labels.loc[ids,task].sum())
            else:events=0
            record={'task':task,'window_h':window,'seed':seed,
                'matching_rule_id':rules,'n_test':len(frame),'n_test_label_known':len(eligible),
                'n_base_pairs':len(original),'n_label_retained_base_pairs':n_label_retained_base_pairs,
                'n_final_pairs':len(retained),
                'n_base_matched':2*len(original),'n_final_matched':2*len(retained),
                'n_positive_final':events,'n_negative_final':2*len(retained)-events,
                'label_retention_fraction':n_label_retained_base_pairs/len(original) if len(original) else np.nan,
                'final_to_base_pair_ratio':len(retained)/len(original) if len(original) else np.nan,
                'rematched_after_label_filter':rematched,'max_abs_smd_final':maximum,
                'n_unassessable_smd_final':missing,'balance_pass':passed,
                'evaluable':passed,'unevaluable_reason':'' if passed else 'final_balance_or_pair_count',
                'balance_threshold':0.1,'minimum_pairs':100}
            records.append(record)
            for stage,rows in (('before',before),('base_matched',after),('final',final)):
                details.extend({'task':task,'window_h':window,'seed':seed,'stage':stage,
                    'matching_rule_id':rules,**r} for r in rows)
            if len(retained):
                retained=retained.copy();retained['task']=task
                retained['window_h']=window;retained['seed']=seed
                retained['matching_rule_id']=rules
                task_pairs.append(retained)
    result=pd.DataFrame(records)
    if len(result)!=len(TASKS)*len(WINDOWS)*len(SEEDS) or result.duplicated(['task','window_h','seed']).any():
        raise ValueError('125 task-specific balance groups incomplete or duplicated')
    atomic_csv(source/'matched_task_balance.csv.gz',result)
    atomic_csv(source/'matched_task_balance_covariates.csv.gz',pd.DataFrame(details))
    pair_table=pd.concat(task_pairs,ignore_index=True) if task_pairs else pd.DataFrame(
        columns=['task','window_h','seed','pair_index','high_stay_id','low_stay_id'])
    atomic_csv(source/'matched_task_pairs.csv.gz',pair_table)
    return result
