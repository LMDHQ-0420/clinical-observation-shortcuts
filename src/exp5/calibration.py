"""Explicit source-validation Platt calibration and read-only evaluation."""
from __future__ import annotations
import hashlib
import itertools
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.linear_model import LogisticRegression
from src.exp1.trainer import group_dir,prepare_frame,atomic_json,atomic_csv
from src.exp1.collect import read_group
from src.exp5.external_validation import read_external
from src.formal.identity import canonical_hash,file_hash,frame_hash
from src.formal.splits import split_frame
from src.formal.statistics import assess

TASK='inhosp_mortality'
WINDOW=24
MODELS=('lr','lgbm')
SEEDS=(42,43,44,45,46)
SETS=('clinical_state_treatment','full_model')
EPS=1e-6
METHOD='logit-logistic-intercept-v1'


def _logit(p):
    return logit(np.clip(np.asarray(p,dtype=float),EPS,1-EPS)).reshape(-1,1)


def _map(p,intercept,slope):
    return expit(intercept+slope*_logit(p).ravel())


def _fit_map(y,p):
    if len(np.unique(y))<2:raise ValueError('Source validation single class')
    fitted=LogisticRegression(C=1e6,solver='lbfgs',max_iter=1000)
    fitted.fit(_logit(p),y)
    return float(fitted.intercept_[0]),float(fitted.coef_[0,0])


def map_path(root,model,seed,predictor_set):
    return root/'calibration'/model/f'seed{seed}'/f'{predictor_set}.json'


def fit_maps(data_root:Path,root:Path,registry:pd.DataFrame,protocol:dict|None=None):
    """Fit only 20 calibration maps; no main model refitting or test-label access."""
    from src.formal.release_guard import check_legacy_write
    check_legacy_write(root, '旧源验证集校准拟合', protocol)
    if protocol is not None:
        rule=protocol['calibration_analysis']
        if (rule['task']!=TASK or rule['window_h']!=WINDOW or
            tuple(rule['models'])!=MODELS or tuple(rule['predictor_sets'])!=SETS or
            tuple(rule['seeds'])!=SEEDS or rule['mapping_count']!=20 or
            rule['method']!=METHOD or rule['probability_clip']!=EPS or
            rule['logistic_regression']!={'C':1e6,'solver':'lbfgs','max_iter':1000}):
            raise ValueError('Calibration implementation differs from frozen protocol')
    records=[]
    for model,seed,predictor_set in itertools.product(MODELS,SEEDS,SETS):
        cell=group_dir(root,TASK,model,WINDOW,seed,'first_measurements',predictor_set)
        manifest=json.loads((cell/'manifest.json').read_text())
        for name,key in (('model.joblib','model_sha256'),('transformer.joblib','transformer_sha256')):
            if file_hash(cell/name)!=manifest[key]:raise ValueError(f'Invalid frozen model: {cell/name}')
        frame=prepare_frame(data_root,TASK,WINDOW,'first_measurements')
        _,validation,_=split_frame(frame,registry,seed)
        fitted=joblib.load(cell/'model.joblib')
        transformer=joblib.load(cell/'transformer.joblib')
        probability=np.asarray(fitted.predict_proba(transformer.transform(validation))).reshape(-1)
        y=validation[TASK].astype(int).to_numpy()
        if len(probability)!=len(y) or not np.isfinite(probability).all():raise ValueError('Invalid source validation probability')
        intercept,slope=_fit_map(y,probability)
        source_id=canonical_hash({'fit_id':manifest['fit_id'],'validation':frame_hash(validation,
            ['subject_id','stay_id',TASK,*manifest['features']]),'method':METHOD,'epsilon':EPS})
        mapping={'status':'complete','method':METHOD,'calibration_id':source_id,
            'fit_id':manifest['fit_id'],'model_sha256':manifest['model_sha256'],
            'transformer_sha256':manifest['transformer_sha256'],
            'task':TASK,'model':model,'window_h':WINDOW,'seed':seed,
            'predictor_set':predictor_set,'n_validation':len(y),
            'n_validation_positive':int(y.sum()),'source_validation_event_rate':float(y.mean()),
            'intercept':intercept,'slope':slope,'source_validation_used_for_early_stopping':bool(manifest['validation_used']),
            'source_identity':source_id}
        path=map_path(root,model,seed,predictor_set)
        atomic_json(path,mapping)
        records.append({**mapping,'mapping_file_sha256':file_hash(path)})
    atomic_csv(root/'exp5/calibration_maps.csv.gz',pd.DataFrame(records))
    return len(records)


def _diagnostic(y,p):
    if len(y)<20 or len(np.unique(y))<2:return np.nan,np.nan,'too_small_or_single_class'
    try:
        a,b=_fit_map(y,p)
        return a,b,''
    except Exception as exc:return np.nan,np.nan,type(exc).__name__


def _bins(y,p,meta,variant):
    x=pd.DataFrame({'y':y,'p':p})
    x['bin']=np.minimum(np.floor(x.p*10).astype(int),9)
    return [{**meta,'variant':variant,'bin_index':i,'bin_low':i/10,'bin_high':(i+1)/10,
        'n':len(g),'predicted_mean':float(g.p.mean()) if len(g) else np.nan,
        'observed_rate':float(g.y.mean()) if len(g) else np.nan,
        'n_positive':int(g.y.sum())} for i in range(10)
        for g in (x.loc[x.bin.eq(i)],)]


def evaluate_maps(root:Path):
    """Read 20 frozen maps and predictions, compute source/external diagnostics."""
    from src.formal.release_guard import check_legacy_write
    check_legacy_write(root, '旧校准评价与概率写入')
    rows,bins=[],[]
    index=pd.read_csv(root/'exp5/calibration_maps.csv.gz')
    by_key={(row.model,int(row.seed),row.predictor_set):row.to_dict() for _,row in index.iterrows()}
    for model,seed,predictor_set in itertools.product(MODELS,SEEDS,SETS):
        path=map_path(root,model,seed,predictor_set)
        mapping=json.loads(path.read_text())
        if file_hash(path)!=by_key[(model,seed,predictor_set)]['mapping_file_sha256']:
            raise ValueError('Calibration map file checksum mismatch')
        if mapping['status']!='complete':raise ValueError('Calibration map incomplete')
        for dataset,reader in (('mimic_iv',read_group),('eicu',read_external)):
            if dataset=='mimic_iv':manifest,frame=reader(root,TASK,model,WINDOW,seed,'first_measurements',predictor_set)
            else:manifest,frame=reader(root,TASK,model,WINDOW,seed,predictor_set)
            if manifest['fit_id']!=mapping['fit_id']:raise ValueError('Calibrator and frozen model mismatch')
            p=frame.probability.to_numpy(dtype=float)
            y=frame.y_true.to_numpy(dtype=int)
            calibrated=_map(p,mapping['intercept'],mapping['slope'])
            constant=np.full(len(y),mapping['source_validation_event_rate'])
            saved=frame[['subject_id','stay_id','hospital_id','y_true','probability']].copy()
            saved['probability_calibrated']=calibrated
            saved['calibration_id']=mapping['calibration_id']
            path=root/'calibration'/model/f'seed{seed}'/f'{predictor_set}_{dataset}_predictions.csv.gz'
            atomic_csv(path,saved)
            groups=[('pooled',None,np.arange(len(y)))]
            if dataset=='eicu':
                groups += [('hospital',hid,index.to_numpy()) for hid,index in frame.groupby('hospital_id',dropna=False).groups.items()]
            for scope,hospital_id,ix in groups:
                yy=y[ix]
                meta={'analysis_id':'calibration-v1','dataset':dataset,'task':TASK,'model':model,
                    'window_h':WINDOW,'seed':seed,'predictor_set':predictor_set,'scope':scope,
                    'hospital_id':hospital_id,'fit_id':manifest['fit_id'],
                    'calibration_id':mapping['calibration_id'],
                    'source_validation_event_rate':mapping['source_validation_event_rate'],
                    'n_validation':mapping['n_validation'],
                    'eligible_hospital':bool(scope!='hospital' or (len(yy)>=100 and yy.sum()>=5 and len(yy)-yy.sum()>=5)),
                    'validation_used_for_early_stopping':mapping['source_validation_used_for_early_stopping']}
                for variant,scores in (('raw',p[ix]),('source_calibrated',calibrated[ix]),
                                       ('source_validation_constant',constant[ix])):
                    met=assess(yy,scores)
                    intercept,slope,reason=_diagnostic(yy,scores) if variant!='source_validation_constant' else (np.nan,np.nan,'constant')
                    rows.append({**meta,'variant':variant,**met,
                        'calibration_intercept_diagnostic':intercept,
                        'calibration_slope_diagnostic':slope,
                        'calibration_diagnostic_reason':reason})
                    bins.extend(_bins(yy,scores,meta,variant))
    out=root/'exp5'
    metrics=pd.DataFrame(rows)
    atomic_csv(out/'calibration_metrics.csv.gz',metrics)
    atomic_csv(out/'calibration_bins.csv.gz',pd.DataFrame(bins))
    summary_input=metrics.loc[metrics.scope.ne('hospital')|metrics.eligible_hospital]
    summary=summary_input.groupby(['dataset','model','predictor_set','scope','variant'],dropna=False,as_index=False).agg(
        n_configs=('seed','size'),n_seed=('seed','nunique'),n_hospital=('hospital_id','nunique'),
        n_mean=('n','mean'),n_positive_mean=('n_positive','mean'),
        auroc_mean=('auroc','mean'),brier_mean=('brier','mean'),
        calibration_intercept_mean=('calibration_intercept_diagnostic','mean'),
        calibration_slope_mean=('calibration_slope_diagnostic','mean'))
    summary['aggregation']='mean_of_seed_or_hospital_seed_config_metrics'
    atomic_csv(out/'calibration_summary.csv.gz',summary)
    return len(metrics),len(bins),len(summary)
