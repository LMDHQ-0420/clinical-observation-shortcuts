"""五任务五算法 24 h 专项扩展；主网格冻结，仅新增状态模型与校准映射。"""
from __future__ import annotations
import os
for _name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_name]='1'
import argparse
import datetime as dt
import hashlib
import itertools
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.exp1.trainer import fit_group,group_dir,atomic_csv,atomic_json,prepare_frame
from src.exp1.collect import read_group
from src.exp5.external_validation import read_external
from src.exp5.calibration import _fit_map,_map,_diagnostic,_bins,METHOD,EPS
from src.formal.identity import file_hash,canonical_hash,frame_hash
from src.formal.splits import split_frame
from src.formal.statistics import assess

BASE=ROOT/'outputs'
STAGE=BASE/'.specialty_expansion_staging'
DATA=ROOT/'data/processed'
CONFIG=ROOT/'configs/default.yaml'
PROTOCOL=ROOT/'configs/analysis_protocol.json'
WORKER={}

def load_protocol():
    protocol=json.loads(PROTOCOL.read_text())
    spec=protocol['specialty_expansion']
    assert len(spec['task_scope'])==len(spec['model_scope'])==len(spec['seeds'])==5
    assert spec['window_h']==24 and len(spec['predictor_sets'])==2
    return protocol,spec

def state_cells(spec):
    return itertools.product(spec['task_scope'],spec['model_scope'],[spec['window_h']],spec['seeds'],spec['predictor_sets'])

def original_cell(task,model,window,seed,predictor_set):
    return group_dir(BASE,task,model,window,seed,'first_measurements',predictor_set)

def enhanced_cell(root,task,model,window,seed,predictor_set):
    return group_dir(root,task,model,window,seed,'first_plus_latest',predictor_set)

def mapping_path(root,task,model,window,seed,predictor_set):
    return root/'calibration'/task/f'{window}h'/model/f'seed{seed}'/f'{predictor_set}.json'

def current_enhanced_root(task,model,seed,predictor_set):
    staged=enhanced_cell(STAGE,task,model,24,seed,predictor_set)
    return STAGE if (staged/'manifest.json').exists() else BASE

def _verify_main(task,model,window,seed,predictor_set):
    cell=original_cell(task,model,window,seed,predictor_set)
    manifest=json.loads((cell/'manifest.json').read_text())
    assert manifest['status']=='complete'
    assert all(manifest[k]==v for k,v in {'task':task,'model':model,'window_h':window,'seed':seed,'state_representation':'first_measurements','predictor_set':predictor_set}.items())
    for name,key in [('model.joblib','model_sha256'),('transformer.joblib','transformer_sha256'),('internal_predictions.csv.gz','prediction_sha256')]:
        assert file_hash(cell/name)==manifest[key],str(cell/name)
    ext=json.loads((cell/'external_manifest.json').read_text())
    assert ext['fit_id']==manifest['fit_id'] and file_hash(cell/'external_predictions.csv.gz')==ext['prediction_sha256']
    return manifest

def reusable_mapping(index:pd.DataFrame,root:Path,task:str,model:str,window:int,
                     seed:int,predictor_set:str,baseline:dict)->bool:
    row=index.loc[(index.task==task)&(index.model==model)&(index.window_h==window)&
                  (index.seed==seed)&(index.predictor_set==predictor_set)]
    if len(row)!=1:return False
    path=(root/row.iloc[0].mapping_path) if 'mapping_path' in row else root/'calibration'/model/f'seed{seed}'/f'{predictor_set}.json'
    if not path.is_file() or file_hash(path)!=row.iloc[0].mapping_file_sha256:return False
    if 'state_representation' in row and row.iloc[0].state_representation!='first_measurements':return False
    mapping=json.loads(path.read_text())
    expected={'task':task,'model':model,'window_h':window,'seed':seed,'predictor_set':predictor_set,
              'fit_id':baseline['fit_id'],'model_sha256':baseline['model_sha256'],
              'transformer_sha256':baseline['transformer_sha256'],
              'source_identity':row.iloc[0].source_identity,'method':METHOD}
    return all(mapping.get(field)==value for field,value in expected.items())

def freeze_plan(workers):
    protocol,spec=load_protocol()
    STAGE.mkdir(parents=True,exist_ok=True)
    shutil.copy2(PROTOCOL,STAGE/'analysis_protocol.json')
    registry=pd.read_parquet(DATA/'split_registry.parquet')
    cfg=yaml.safe_load(CONFIG.read_text())
    old_maps=pd.read_csv(BASE/'exp5/calibration_maps.csv.gz')
    rows=[]
    for task,model,window,seed,predictor_set in state_cells(spec):
        baseline=_verify_main(task,model,window,seed,predictor_set)
        plan=fit_group(cfg,DATA,STAGE,protocol,task,model,window,seed,'first_plus_latest',predictor_set,registry,action='plan')
        prior=enhanced_cell(BASE,task,model,window,seed,predictor_set)
        if plan['fit_action']=='reuse_prior_verified':
            old=json.loads((prior/'manifest.json').read_text())
            assert old['prediction_id']==plan['prediction_id'] and file_hash(prior/'internal_predictions.csv.gz')==old['prediction_sha256']
        map_reuse=reusable_mapping(old_maps,BASE,task,model,window,seed,predictor_set,baseline)
        rows.append({'task':task,'model':model,'window_h':window,'seed':seed,'predictor_set':predictor_set,
                     'state_representation':'first_plus_latest','base_fit_id':baseline['fit_id'],
                     'base_prediction_id':baseline['prediction_id'],'base_evaluation_id':baseline['evaluation_id'],
                     'enhanced_fit_id':plan['fit_id'],'enhanced_prediction_id':plan['prediction_id'],
                     'enhanced_evaluation_id':plan['evaluation_id'],'enhanced_features_json':json.dumps(plan['features']),
                     'n_train':plan['n_train'],'n_validation':plan['n_validation'],'n_test':plan['n_test'],
                     'n_positive_test':plan['positive_test'],'enhanced_action':plan['fit_action'],
                     'calibration_action':'reuse_verified' if map_reuse else 'fit_new',
                     'base_path':str(original_cell(task,model,window,seed,predictor_set).relative_to(ROOT)),
                     'enhanced_path':str(enhanced_cell(STAGE,task,model,window,seed,predictor_set).relative_to(ROOT)),
                     'calibration_path':str(mapping_path(STAGE,task,model,window,seed,predictor_set).relative_to(ROOT)),
                     'status':'planned'})
    table=pd.DataFrame(rows)
    keys=['task','model','window_h','seed','predictor_set']
    assert len(table)==250 and not table.duplicated(keys).any()
    atomic_csv(STAGE/'specialty_plan.csv.gz',table)
    print('plan:',len(table),'enhanced',table.enhanced_action.value_counts().to_dict(),'calibration',table.calibration_action.value_counts().to_dict(),flush=True)

def _init_worker():
    protocol,_=load_protocol()
    WORKER.update(config=yaml.safe_load(CONFIG.read_text()),protocol=protocol,registry=pd.read_parquet(DATA/'split_registry.parquet'))

def _train_one(key):
    task,model,window,seed,predictor_set=key
    out=fit_group(WORKER['config'],DATA,STAGE,WORKER['protocol'],task,model,window,seed,'first_plus_latest',predictor_set,WORKER['registry'])
    return key,out['fit_source']

def _infer_one(key):
    task,model,window,seed,predictor_set=key
    out=fit_group(WORKER['config'],DATA,STAGE,WORKER['protocol'],task,model,window,seed,'first_plus_latest',predictor_set,WORKER['registry'],action='infer')
    return key,out['prediction_id']

def _parallel(keys,fn,workers):
    with ProcessPoolExecutor(max_workers=workers,initializer=_init_worker) as pool:
        fut={pool.submit(fn,key):key for key in keys}
        for i,f in enumerate(as_completed(fut),1):
            try: value=f.result()
            except Exception:
                for x in fut:x.cancel()
                raise
            if i%10==0 or i==len(fut):print(fn.__name__,i,'/',len(fut),value,flush=True)

def train(workers):
    plan=pd.read_csv(STAGE/'specialty_plan.csv.gz')
    keys=[(r.task,r.model,int(r.window_h),int(r.seed),r.predictor_set) for r in plan.itertuples() if r.enhanced_action!='reuse_prior_verified']
    _parallel(keys,_train_one,workers)

def infer(workers):
    plan=pd.read_csv(STAGE/'specialty_plan.csv.gz')
    keys=[(r.task,r.model,int(r.window_h),int(r.seed),r.predictor_set) for r in plan.itertuples() if r.enhanced_action!='reuse_prior_verified']
    _parallel(keys,_infer_one,workers)

def _state_one(key):
    task,model,window,seed=key
    sources={}
    probs={}
    manifests={}
    reference=None
    metric_rows=[]
    protocol,spec=load_protocol()
    for state in ('first_measurements','first_plus_latest'):
        for predictor_set in spec['predictor_sets']:
            root=BASE if state=='first_measurements' else current_enhanced_root(task,model,seed,predictor_set)
            manifest,frame=read_group(root,task,model,window,seed,state,predictor_set)
            if reference is None:reference=frame
            elif not all(np.array_equal(frame[col].to_numpy(),reference[col].to_numpy()) for col in ('subject_id','stay_id','y_true')):
                raise ValueError(f'四组状态预测患者或标签未严格配对: {key}')
            k=(state,predictor_set)
            probs[k]=frame.probability.to_numpy(dtype=float)
            manifests[k]=manifest
            metric_rows.append({'analysis_id':spec['analysis_id'],'task':task,'model':model,'window_h':window,'seed':seed,
                                'state_representation':state,'predictor_set':predictor_set,'fit_id':manifest['fit_id'],
                                'evaluation_id':manifest['evaluation_id'],'prediction_id':manifest['prediction_id'],
                                'cohort_id':manifest['cohort_id'],'split_id':manifest['split_id'],
                                'fit_source':'verified_prior_fit' if root==BASE else manifest['fit_source'],
                                **assess(frame.y_true.to_numpy(),probs[k])})
    y=reference.y_true.to_numpy(dtype=int)
    def calculate(ix):
        vals={k:assess(y[ix],p[ix])['auroc'] for k,p in probs.items()}
        b=vals[('first_measurements','full_model')]-vals[('first_measurements','clinical_state_treatment')]
        a=vals[('first_plus_latest','full_model')]-vals[('first_plus_latest','clinical_state_treatment')]
        return {'observation_gain_before':b,'observation_gain_after':a,'observation_gain_change':a-b,
                'baseline_reference_auroc_change':vals[('first_plus_latest','clinical_state_treatment')]-vals[('first_measurements','clinical_state_treatment')],
                'baseline_full_auroc_change':vals[('first_plus_latest','full_model')]-vals[('first_measurements','full_model')]}
    observed=calculate(np.arange(len(y)))
    bootstrap_seed=int.from_bytes(hashlib.sha256(f'specialty-state/{task}/{model}/{window}/{seed}'.encode()).digest()[:8],'big')
    rng=np.random.default_rng(bootstrap_seed)
    draws={name:[] for name in observed}
    invalid=0
    for _ in range(spec['state_patient_bootstrap']):
        ix=rng.integers(0,len(y),len(y))
        if len(np.unique(y[ix]))<2:
            invalid+=1
            continue
        for name,value in calculate(ix).items():draws[name].append(value)
    row={'analysis_id':spec['analysis_id'],'task':task,'model':model,'window_h':window,'seed':seed,
         'state_representation_before':'first_measurements','state_representation_after':'first_plus_latest',
         'n':len(y),'n_positive':int(y.sum()),'n_negative':int(len(y)-y.sum()),
         'bootstrap_unit':'patient','bootstrap_seed':bootstrap_seed,
         'bootstrap_requested':spec['state_patient_bootstrap'],'bootstrap_valid':len(draws['observation_gain_change']),
         'bootstrap_invalid_single_class':invalid,'evaluable':bool(np.isfinite(observed['observation_gain_change'])),
         'unevaluable_reason':'' if np.isfinite(observed['observation_gain_change']) else 'single_class',
         **{f'fit_id_{state}_{ps}':manifests[state,ps]['fit_id'] for state,ps in probs},**observed}
    for name,sample in draws.items():
        row[f'{name}_ci_low']=float(np.quantile(sample,.025)) if sample else np.nan
        row[f'{name}_ci_high']=float(np.quantile(sample,.975)) if sample else np.nan
    return metric_rows,row

def state_evaluate(workers):
    _,spec=load_protocol()
    keys=list(itertools.product(spec['task_scope'],spec['model_scope'],[spec['window_h']],spec['seeds']))
    metrics=[];contrasts=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fut={pool.submit(_state_one,key):key for key in keys}
        for i,f in enumerate(as_completed(fut),1):
            part,row=f.result();metrics.extend(part);contrasts.append(row)
            if i%5==0 or i==len(fut):print('state',i,'/',len(fut),row['task'],row['model'],row['seed'],flush=True)
    metric=pd.DataFrame(metrics);contrast=pd.DataFrame(contrasts)
    assert len(metric)==500 and len(contrast)==125
    assert not metric.duplicated(['task','model','window_h','seed','state_representation','predictor_set']).any()
    assert not contrast.duplicated(['task','model','window_h','seed']).any()
    out=STAGE/'exp2';atomic_csv(out/'state_control_metrics.csv.gz',metric);atomic_csv(out/'state_control_contrasts.csv.gz',contrast)
    names=['baseline_reference_auroc_change','baseline_full_auroc_change','observation_gain_before','observation_gain_after','observation_gain_change']
    agg={name:(name,'mean') for name in names}
    agg.update({name+'_sd':(name,'std') for name in names})
    summary=contrast.groupby(['task','model','window_h'],as_index=False).agg(n_seeds=('seed','nunique'),n_test_mean=('n','mean'),n_positive_mean=('n_positive','mean'),**agg)
    summary.insert(0,'analysis_id',spec['analysis_id']);summary['complete_config']=summary.n_seeds.eq(5)
    assert len(summary)==25 and summary.complete_config.all()
    atomic_csv(out/'state_control_summary.csv.gz',summary)
    refs=metric[['task','model','window_h','seed','state_representation','predictor_set','fit_id','prediction_id','evaluation_id','fit_source']]
    atomic_csv(out/'state_control_model_refs.csv.gz',refs)
    cohort=pd.read_parquet(DATA/'mimic_iv_24h.parquet',columns=['stay_id',*spec['task_scope']])
    side=pd.read_parquet(DATA/'mimic_iv_clinical_state.parquet')
    side=side.loc[side.window_h.eq(24),['stay_id',*[f'{v}_observed' for v in ('hr','sbp','dbp','temp','rr','spo2')]]]
    joined=cohort.merge(side,on='stay_id',validate='one_to_one')
    if len(joined)!=len(cohort):raise ValueError('最新状态覆盖表与风险集不一致')
    coverage=[]
    for task in spec['task_scope']:
        known=joined[task].notna()
        for vital in ('hr','sbp','dbp','temp','rr','spo2'):
            seen=joined.loc[known,f'{vital}_observed'].fillna(False).astype(bool)
            coverage.append({'analysis_id':spec['analysis_id'],'task':task,'window_h':24,'vital':vital,
                             'n_risk_set':len(joined),'n_known':int(known.sum()),'n_unknown':int((~known).sum()),
                             'n_positive':int(joined.loc[known,task].sum()),'n_observed':int(seen.sum()),
                             'coverage_among_known':float(seen.mean())})
    atomic_csv(out/'state_control_task_coverage.csv.gz',pd.DataFrame(coverage))
    print('state complete',len(metric),len(contrast),len(summary),flush=True)

def calibrate(workers):
    protocol,spec=load_protocol()
    plan=pd.read_csv(STAGE/'specialty_plan.csv.gz')
    registry=pd.read_parquet(DATA/'split_registry.parquet')
    rows=[]
    for i,r in enumerate(plan.itertuples(),1):
        task,model,window,seed,ps=r.task,r.model,int(r.window_h),int(r.seed),r.predictor_set
        cell=original_cell(task,model,window,seed,ps)
        original=_verify_main(task,model,window,seed,ps)
        path=mapping_path(STAGE,task,model,window,seed,ps)
        if r.calibration_action=='reuse_verified':
            index=pd.read_csv(BASE/'exp5/calibration_maps.csv.gz')
            record=index.loc[(index.task==task)&(index.model==model)&(index.window_h==window)&(index.seed==seed)&(index.predictor_set==ps)]
            if len(record)!=1:raise ValueError('复用映射索引缺项或重复')
            legacy=BASE/record.iloc[0].mapping_path if 'mapping_path' in record else BASE/'calibration'/model/f'seed{seed}'/f'{ps}.json'
            if file_hash(legacy)!=record.iloc[0].mapping_file_sha256:raise ValueError('复用映射 SHA 不一致')
            mapping=json.loads(legacy.read_text())
            expected={'fit_id':original['fit_id'],'task':task,'model':model,'window_h':window,'seed':seed,
                      'predictor_set':ps,'model_sha256':original['model_sha256'],
                      'transformer_sha256':original['transformer_sha256'],
                      'source_identity':record.iloc[0].source_identity,'method':METHOD}
            if any(mapping.get(field)!=value for field,value in expected.items()):
                raise ValueError('复用映射的完整身份与来源不一致')
            path.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(legacy,path)
            source='verified_prior_mapping'
        elif path.is_file():
            mapping=json.loads(path.read_text())
            assert mapping['fit_id']==original['fit_id'] and mapping['task']==task and mapping['window_h']==window
            source='verified_staging_mapping'
        else:
            frame=prepare_frame(DATA,task,window,'first_measurements')
            _,validation,_=split_frame(frame,registry,seed)
            model_obj=joblib.load(cell/'model.joblib')
            transformer=joblib.load(cell/'transformer.joblib')
            probability=np.asarray(model_obj.predict_proba(transformer.transform(validation))).reshape(-1)
            y=validation[task].astype(int).to_numpy()
            if len(probability)!=len(y) or not np.isfinite(probability).all():raise ValueError(f'源验证概率无效: {task}/{model}/{seed}/{ps}')
            intercept,slope=_fit_map(y,probability)
            source_id=canonical_hash({'fit_id':original['fit_id'],'validation':frame_hash(validation,['subject_id','stay_id',task,*original['features']]),'method':METHOD,'epsilon':EPS})
            mapping={'status':'complete','method':METHOD,'calibration_id':source_id,'fit_id':original['fit_id'],
                     'model_sha256':original['model_sha256'],'transformer_sha256':original['transformer_sha256'],
                     'task':task,'model':model,'window_h':window,'seed':seed,'predictor_set':ps,
                     'state_representation':'first_measurements','n_validation':len(y),'n_validation_positive':int(y.sum()),
                     'source_validation_event_rate':float(y.mean()),'intercept':intercept,'slope':slope,
                     'source_validation_used_for_early_stopping':bool(original['validation_used']),
                     'source_identity':source_id,'probability_clip':EPS,'converged':True}
            atomic_json(path,mapping)
            source='new_source_validation_fit'
        rows.append({'analysis_id':spec['analysis_id'],'source':source,'mapping_path':str(path.relative_to(STAGE)),
                     'mapping_file_sha256':file_hash(path),**mapping,'state_representation':'first_measurements'})
        if i%10==0 or i==len(plan):print('calibrate',i,'/',len(plan),source,flush=True)
    table=pd.DataFrame(rows)
    assert len(table)==250 and not table.duplicated(['task','model','window_h','seed','predictor_set']).any()
    atomic_csv(STAGE/'exp5/calibration_maps.csv.gz',table)
    print('calibration maps',table.source.value_counts().to_dict(),flush=True)

def _calibration_one(key):
    task,model,window,seed,ps=key
    protocol,spec=load_protocol()
    mp=mapping_path(STAGE,task,model,window,seed,ps)
    mapping=json.loads(mp.read_text())
    assert mapping['fit_id']==_verify_main(task,model,window,seed,ps)['fit_id']
    rows=[];bins=[]
    for dataset in ('mimic_iv','eicu'):
        if dataset=='mimic_iv':manifest,frame=read_group(BASE,task,model,window,seed,'first_measurements',ps)
        else:manifest,frame=read_external(BASE,task,model,window,seed,ps)
        if manifest['fit_id']!=mapping['fit_id']:raise ValueError('校准映射与冻结风险模型不对应')
        y=frame.y_true.to_numpy(dtype=int)
        raw=frame.probability.to_numpy(dtype=float)
        calibrated=_map(raw,mapping['intercept'],mapping['slope'])
        constant=np.full(len(y),mapping['source_validation_event_rate'])
        if not np.isfinite(calibrated).all():raise ValueError('校准概率非有限')
        saved=frame[['subject_id','stay_id','hospital_id','y_true']].copy()
        saved['probability_raw']=raw;saved['probability_calibrated']=calibrated
        saved['fit_id']=mapping['fit_id'];saved['calibration_id']=mapping['calibration_id']
        predpath=mapping_path(STAGE,task,model,window,seed,ps).parent/f'{ps}_{dataset}_predictions.csv.gz'
        atomic_csv(predpath,saved)
        groups=[('pooled',None,np.arange(len(y)))]
        if dataset=='eicu':
            groups += [('hospital',hid,np.asarray(ix,dtype=int)) for hid,ix in frame.groupby('hospital_id',dropna=False).groups.items()]
        for scope,hid,ix in groups:
            yy=y[ix]
            meta={'analysis_id':spec['analysis_id'],'dataset':dataset,'scope':scope,'task':task,'model':model,
                  'window_h':window,'seed':seed,'predictor_set':ps,'state_representation':'first_measurements',
                  'hospital_id':hid,'fit_id':manifest['fit_id'],'evaluation_id':manifest['evaluation_id'],
                  'calibration_id':mapping['calibration_id'],'calibration_file_sha256':file_hash(mp),
                  'source_validation_event_rate':mapping['source_validation_event_rate'],
                  'n_validation':mapping['n_validation'],'eligible_hospital':bool(scope!='hospital' or (len(yy)>=100 and yy.sum()>=5 and len(yy)-yy.sum()>=5)),
                  'sensitivity_eligible':bool(scope!='hospital' or (yy.sum()>=50 and len(yy)-yy.sum()>=50)),
                  'validation_used_for_early_stopping':mapping['source_validation_used_for_early_stopping'],
                  'mapping_slope':mapping['slope'],'mapping_intercept':mapping['intercept']}
            scores={'raw':raw[ix],'source_calibrated':calibrated[ix],'source_validation_constant':constant[ix]}
            raw_auc=assess(yy,scores['raw'])['auroc']
            for variant,prob in scores.items():
                met=assess(yy,prob)
                diag_a,diag_b,reason=_diagnostic(yy,prob) if variant!='source_validation_constant' else (np.nan,np.nan,'constant')
                rows.append({**meta,'variant':variant,**met,'calibration_intercept_diagnostic':diag_a,
                             'calibration_slope_diagnostic':diag_b,'calibration_diagnostic_reason':reason,
                             'auroc_change_from_raw':met['auroc']-raw_auc if np.isfinite(raw_auc) and np.isfinite(met['auroc']) else np.nan,
                             'negative_mapping_slope':bool(mapping['slope']<0)})
                bins.extend(_bins(yy,prob,meta,variant))
    shard=STAGE/'exp5/shards'/f'{task}_{model}_{window}h_seed{seed}_{ps}'
    atomic_csv(Path(str(shard)+'_metrics.csv.gz'),pd.DataFrame(rows))
    atomic_csv(Path(str(shard)+'_bins.csv.gz'),pd.DataFrame(bins))
    return key,len(rows),len(bins)

def calibration_evaluate(workers):
    _,spec=load_protocol()
    plan=pd.read_csv(STAGE/'specialty_plan.csv.gz')
    keys=[(r.task,r.model,int(r.window_h),int(r.seed),r.predictor_set) for r in plan.itertuples()]
    needed=[]
    for task,model,window,seed,ps in keys:
        shard=STAGE/'exp5/shards'/f'{task}_{model}_{window}h_seed{seed}_{ps}'
        if not Path(str(shard)+'_metrics.csv.gz').is_file() or not Path(str(shard)+'_bins.csv.gz').is_file():needed.append((task,model,window,seed,ps))
    if needed:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            fut={pool.submit(_calibration_one,key):key for key in needed}
            for i,f in enumerate(as_completed(fut),1):
                result=f.result()
                if i%5==0 or i==len(fut):print('calibration evaluation',i,'/',len(fut),result,flush=True)
    metrics=[];bins=[]
    for task,model,window,seed,ps in keys:
        shard=STAGE/'exp5/shards'/f'{task}_{model}_{window}h_seed{seed}_{ps}'
        metrics.append(pd.read_csv(str(shard)+'_metrics.csv.gz'))
        bins.append(pd.read_csv(str(shard)+'_bins.csv.gz'))
    m=pd.concat(metrics,ignore_index=True);b=pd.concat(bins,ignore_index=True)
    mkey=['dataset','scope','task','model','window_h','seed','predictor_set','hospital_id','variant']
    assert not m.duplicated(mkey).any() and len(keys)==250
    atomic_csv(STAGE/'exp5/calibration_metrics.csv.gz',m)
    atomic_csv(STAGE/'exp5/calibration_bins.csv.gz',b)
    group=['dataset','scope','task','model','window_h','predictor_set','variant']
    s=m.loc[(m.scope!='hospital')|m.eligible_hospital].groupby(group,as_index=False).agg(
        n_configurations=('seed','size'),n_seeds=('seed','nunique'),n_hospitals=('hospital_id','nunique'),
        n_mean=('n','mean'),n_positive_mean=('n_positive','mean'),auroc_mean=('auroc','mean'),brier_mean=('brier','mean'),
        calibration_intercept_mean=('calibration_intercept_diagnostic','mean'),calibration_slope_mean=('calibration_slope_diagnostic','mean'),
        auroc_change_from_raw_mean=('auroc_change_from_raw','mean'))
    s.insert(0,'analysis_id',spec['analysis_id']);s['aggregation']='mean_of_seed_or_hospital_seed_config_metrics'
    atomic_csv(STAGE/'exp5/calibration_summary.csv.gz',s)
    probability_evaluate(workers,m)
    print('calibration evaluation complete',len(m),len(b),len(s),flush=True)

def _hospital_intervals_one(key):
    task,model=key
    _,spec=load_protocol()
    seed_frames={}
    for seed in spec['seeds']:
        parts={}
        for ps in spec['predictor_sets']:
            path=mapping_path(STAGE,task,model,24,seed,ps).parent/f'{ps}_eicu_predictions.csv.gz'
            parts[ps]=pd.read_csv(path)
        a,b=(parts[ps] for ps in spec['predictor_sets'])
        if not np.array_equal(a.stay_id,b.stay_id) or not np.array_equal(a.y_true,b.y_true):
            raise ValueError('两输入组外部患者错位')
        seed_frames[seed]=parts
    reference=seed_frames[spec['seeds'][0]][spec['predictor_sets'][0]]
    for seed in spec['seeds'][1:]:
        frame=seed_frames[seed][spec['predictor_sets'][0]]
        if not np.array_equal(reference.stay_id,frame.stay_id) or not np.array_equal(reference.y_true,frame.y_true):
            raise ValueError('外部五种子患者错位')
    rows=[]
    for hospital_id,part in reference.groupby('hospital_id',dropna=False):
        ix=part.index.to_numpy(dtype=int);y=part.y_true.to_numpy(dtype=int)
        npos=int(y.sum())
        if len(y)<100 or npos<5 or len(y)-npos<5:continue
        arr={}
        for variant,column in [('raw','probability_raw'),('source_calibrated','probability_calibrated')]:
            for ps in spec['predictor_sets']:
                arr[variant,ps]=np.stack([seed_frames[seed][ps].iloc[ix][column].to_numpy(dtype=float) for seed in spec['seeds']])
        identity=f'specialty-probability/{task}/{model}/24/{hospital_id}'
        bootstrap_seed=int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8],'big')
        rng=np.random.default_rng(bootstrap_seed)
        draws={(variant,metric):[] for variant in ('raw','source_calibrated') for metric in ('observation_gain','brier_improvement')}
        invalid=0
        for _ in range(spec['hospital_patient_bootstrap']):
            draw=rng.integers(0,len(y),len(y));yy=y[draw]
            if yy.sum()==0 or yy.sum()==len(yy):invalid+=1;continue
            for variant in ('raw','source_calibrated'):
                gs=[];bs=[]
                for j in range(len(spec['seeds'])):
                    a=assess(yy,arr[variant,'clinical_state_treatment'][j,draw])
                    b=assess(yy,arr[variant,'full_model'][j,draw])
                    gs.append(b['auroc']-a['auroc']);bs.append(a['brier']-b['brier'])
                draws[variant,'observation_gain'].append(float(np.mean(gs)))
                draws[variant,'brier_improvement'].append(float(np.mean(bs)))
        for variant in ('raw','source_calibrated'):
            row={'analysis_id':spec['analysis_id'],'task':task,'model':model,'window_h':24,'hospital_id':hospital_id,
                 'variant':variant,'bootstrap_unit':'patient_shared_across_seeds_and_models',
                 'bootstrap_seed':bootstrap_seed,'bootstrap_requested':spec['hospital_patient_bootstrap'],
                 'bootstrap_valid':len(draws[variant,'observation_gain']),'bootstrap_invalid_single_class':invalid}
            for metric in ('observation_gain','brier_improvement'):
                values=draws[variant,metric]
                row[f'{metric}_ci_low']=float(np.quantile(values,.025)) if values else np.nan
                row[f'{metric}_ci_high']=float(np.quantile(values,.975)) if values else np.nan
            rows.append(row)
    atomic_csv(STAGE/'exp5/interval_shards'/f'{task}_{model}.csv.gz',pd.DataFrame(rows))
    return key,len(rows)

def probability_evaluate(workers,m):
    _,spec=load_protocol()
    keys=['dataset','scope','task','model','window_h','seed','hospital_id','variant']
    ref=m.loc[m.predictor_set.eq('clinical_state_treatment')].copy()
    full=m.loc[m.predictor_set.eq('full_model')].copy()
    cols=keys+['auroc','brier','fit_id','evaluation_id','evaluable','unevaluable_reason','n','n_positive','n_negative','eligible_hospital','sensitivity_eligible']
    contrast=ref[cols].merge(full[cols],on=keys,suffixes=('_reference','_full'),validate='one_to_one')
    for name in ('n','n_positive','n_negative','evaluation_id','eligible_hospital','sensitivity_eligible'):
        if not contrast[f'{name}_reference'].equals(contrast[f'{name}_full']):raise ValueError(f'概率对照身份不一致: {name}')
    contrast['observation_gain']=contrast.auroc_full-contrast.auroc_reference
    contrast['brier_improvement']=contrast.brier_reference-contrast.brier_full
    contrast['brier_difference']=-contrast.brier_improvement
    contrast['evaluable']=contrast.evaluable_reference&contrast.evaluable_full
    contrast['unevaluable_reason']=np.where(contrast.evaluable,'','single_class_or_missing')
    contrast['analysis_id']=spec['analysis_id']
    atomic_csv(STAGE/'exp5/probability_metrics.csv.gz',m)
    interval_keys=list(itertools.product(spec['task_scope'],spec['model_scope']))
    needed=[key for key in interval_keys if not (STAGE/'exp5/interval_shards'/f'{key[0]}_{key[1]}.csv.gz').is_file()]
    if needed:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            fut={pool.submit(_hospital_intervals_one,key):key for key in needed}
            for i,f in enumerate(as_completed(fut),1):
                result=f.result()
                print('hospital paired intervals',i,'/',len(fut),result,flush=True)
    intervals=pd.concat([pd.read_csv(STAGE/'exp5/interval_shards'/f'{task}_{model}.csv.gz') for task,model in interval_keys],ignore_index=True)
    contrast=contrast.merge(intervals.drop(columns=['analysis_id','window_h']),on=['task','model','hospital_id','variant'],how='left',validate='many_to_one')
    atomic_csv(STAGE/'exp5/probability_contrasts.csv.gz',contrast)
    hosp=contrast.loc[(contrast.dataset=='eicu')&(contrast.scope=='hospital')].copy()
    group=['task','model','window_h','hospital_id','variant']
    summary=hosp.groupby(group,as_index=False).agg(n_seeds=('seed','nunique'),n=('n_reference','first'),n_positive=('n_positive_reference','first'),n_negative=('n_negative_reference','first'),
       eligible=('eligible_hospital_reference','all'),sensitivity_eligible=('sensitivity_eligible_reference','all'),
       observation_gain=('observation_gain','mean'),brier_improvement=('brier_improvement','mean'),brier_difference=('brier_difference','mean'))
    summary['complete_config']=summary.n_seeds.eq(5);summary['scope']='hospital';summary['analysis_id']=spec['analysis_id']
    summary=summary.merge(intervals.drop(columns=['analysis_id','window_h']),on=['task','model','hospital_id','variant'],how='left',validate='one_to_one')
    overall=[]
    for (task,model,variant),part in summary.loc[summary.complete_config&summary.eligible].groupby(['task','model','variant']):
        row={'analysis_id':spec['analysis_id'],'task':task,'model':model,'window_h':24,'variant':variant,
             'scope':'hospital_equal_overall','n_hospitals':len(part),'n_seeds':5,'complete_config':True,
             'bootstrap_unit':'hospital','bootstrap_requested':spec['hospital_bootstrap'],'bootstrap_valid':spec['hospital_bootstrap']}
        seed=int.from_bytes(hashlib.sha256(f'specialty-hospitals/{task}/{model}'.encode()).digest()[:8],'big')
        row['bootstrap_seed']=seed
        rng=np.random.default_rng(seed);ix=rng.integers(0,len(part),(spec['hospital_bootstrap'],len(part)))
        for metric in ('observation_gain','brier_improvement','brier_difference'):
            values=part[metric].to_numpy(dtype=float);draws=values[ix].mean(axis=1)
            row[metric]=float(values.mean());row[f'{metric}_ci_low']=float(np.quantile(draws,.025));row[f'{metric}_ci_high']=float(np.quantile(draws,.975))
        overall.append(row)
    atomic_csv(STAGE/'exp5/probability_summary.csv.gz',pd.concat([summary,pd.DataFrame(overall)],ignore_index=True))
    print('probability',len(m),len(contrast),len(summary),len(overall),flush=True)

def validate(workers):
    protocol,spec=load_protocol()
    errors=[]
    plan=pd.read_csv(STAGE/'specialty_plan.csv.gz')
    keys=['task','model','window_h','seed','predictor_set']
    if len(plan)!=250 or plan.duplicated(keys).any():errors.append('专项计划不是 250 个唯一配置')
    for r in plan.itertuples():
        task,model,window,seed,ps=r.task,r.model,int(r.window_h),int(r.seed),r.predictor_set
        try:
            original=_verify_main(task,model,window,seed,ps)
            if original['fit_id']!=r.base_fit_id or original['prediction_id']!=r.base_prediction_id:raise ValueError('主模型身份变化')
            root=current_enhanced_root(task,model,seed,ps)
            man,frame=read_group(root,task,model,window,seed,'first_plus_latest',ps)
            if man['fit_id']!=r.enhanced_fit_id or man['prediction_id']!=r.enhanced_prediction_id:raise ValueError('增强模型身份变化')
            if len(man['features'])!=len(set(man['features'])) or not all(v+'_latest' in man['features'] for v in ('hr','sbp','dbp','temp','rr','spo2')):raise ValueError('六项最新值未进入输入')
            path=mapping_path(STAGE,task,model,window,seed,ps)
            mp=json.loads(path.read_text())
            if mp['fit_id']!=original['fit_id'] or mp['task']!=task or mp['model']!=model or mp['window_h']!=window:raise ValueError('校准映射跨配置')
            if mp['method']!=METHOD or mp['source_validation_event_rate']<=0 or mp['source_validation_event_rate']>=1:raise ValueError('校准协议不符')
        except Exception as exc:errors.append(f'{task}/{model}/{window}/{seed}/{ps}: {exc!r}')
    try:
        side=pd.read_parquet(DATA/'mimic_iv_clinical_state.parquet')
        side=side.loc[side.window_h.eq(24)]
        for vital in ('hr','sbp','dbp','temp','rr','spo2'):
            observed=side[f'{vital}_observed'].fillna(False).astype(bool)
            available=pd.to_datetime(side.loc[observed,f'{vital}_available_time'])
            chart=pd.to_datetime(side.loc[observed,f'{vital}_charttime'])
            cutoff=pd.to_datetime(side.loc[observed,'prediction_cutoff'])
            if (available>=cutoff).any() or (chart>available).any():
                raise ValueError(f'{vital} 的最新状态存在截点后信息')
    except Exception as exc:errors.append(f'六项最新值时间可用性: {exc!r}')
    tables={
      'exp2/state_control_metrics.csv.gz':(500,['task','model','window_h','seed','state_representation','predictor_set']),
      'exp2/state_control_contrasts.csv.gz':(125,['task','model','window_h','seed']),
      'exp2/state_control_summary.csv.gz':(25,['task','model','window_h']),
      'exp2/state_control_model_refs.csv.gz':(500,['task','model','window_h','seed','state_representation','predictor_set']),
      'exp2/state_control_task_coverage.csv.gz':(30,['task','window_h','vital']),
      'exp5/calibration_maps.csv.gz':(250,keys),
      'exp5/calibration_convergence_audit.csv.gz':(250,keys),
      'exp5/calibration_probability_audit.csv.gz':(500,keys+['dataset']),
      'exp5/calibration_metrics.csv.gz':(None,['dataset','scope','task','model','window_h','seed','predictor_set','hospital_id','variant']),
      'exp5/calibration_bins.csv.gz':(None,['dataset','scope','task','model','window_h','seed','predictor_set','hospital_id','variant','bin_index']),
      'exp5/probability_metrics.csv.gz':(None,['dataset','scope','task','model','window_h','seed','predictor_set','hospital_id','variant']),
      'exp5/probability_contrasts.csv.gz':(None,['dataset','scope','task','model','window_h','seed','hospital_id','variant']),
      'exp5/probability_summary.csv.gz':(None,['task','model','window_h','hospital_id','variant','scope'])}
    for relative,(expected,key) in tables.items():
        try:
            df=pd.read_csv(STAGE/relative)
            if expected and len(df)!=expected:raise ValueError(f'行数 {len(df)}，预期 {expected}')
            if df.duplicated(key).any():raise ValueError('唯一键重复')
            if 'analysis_id' in df and not df.analysis_id.eq(spec['analysis_id']).all():raise ValueError('专项分析身份混杂')
            if {'n','n_positive','n_negative'}.issubset(df.columns):
                complete_counts=df[['n','n_positive','n_negative']].notna().all(axis=1)
                if not df.loc[complete_counts,'n'].eq(df.loc[complete_counts,'n_positive']+df.loc[complete_counts,'n_negative']).all():raise ValueError('人数与事件数不一致')
        except Exception as exc:errors.append(f'{relative}: {exc!r}')
    try:
        state=pd.read_csv(STAGE/'exp2/state_control_contrasts.csv.gz')
        if not state.bootstrap_requested.eq(2000).all() or not (state.bootstrap_valid+state.bootstrap_invalid_single_class).eq(2000).all():raise ValueError('状态抽样计数不一致')
        if not np.allclose(state.observation_gain_after-state.observation_gain_before,state.observation_gain_change,atol=1e-10):raise ValueError('观察增益方向错误')
        contrasts=pd.read_csv(STAGE/'exp5/probability_contrasts.csv.gz')
        if not np.allclose(contrasts.brier_difference,-contrasts.brier_improvement,equal_nan=True):raise ValueError('Brier 差值方向错误')
        if not np.allclose(contrasts.brier_reference-contrasts.brier_full,contrasts.brier_improvement,equal_nan=True):raise ValueError('Brier 配对差错误')
        overview=pd.read_csv(STAGE/'exp5/probability_summary.csv.gz')
        overview=overview.loc[overview.scope.eq('hospital_equal_overall')]
        for (task,model),part in overview.groupby(['task','model']):
            if part.bootstrap_seed.nunique()!=1 or part.n_hospitals.nunique()!=1:
                raise ValueError(f'原始与校准医院抽样或分母不一致: {task}/{model}')
        import gzip,io,subprocess
        historical_commit='f00feff3801f1a14e46fcb87fd238392848d5a51'
        prior_state=pd.read_csv(io.BytesIO(gzip.decompress(subprocess.check_output(['git','show',f'{historical_commit}:outputs/exp2/state_control_contrasts.csv.gz'],cwd=ROOT))))
        old_join=prior_state.merge(state,on=['task','model','window_h','seed'],suffixes=('_prior','_new'),validate='one_to_one')
        if len(old_join)!=len(prior_state):raise ValueError('历史状态对照缺失')
        for name in ('baseline_reference_auroc_change','baseline_full_auroc_change','observation_gain_before','observation_gain_after','observation_gain_change'):
            if not np.array_equal(old_join[name+'_prior'].to_numpy(),old_join[name+'_new'].to_numpy()):
                raise ValueError(f'历史状态点估计改变: {name}')
        prior_maps=pd.read_csv(io.BytesIO(gzip.decompress(subprocess.check_output(['git','show',f'{historical_commit}:outputs/exp5/calibration_maps.csv.gz'],cwd=ROOT))))
        maps=pd.read_csv(STAGE/'exp5/calibration_maps.csv.gz')
        overlap=prior_maps.merge(maps,on=['task','model','window_h','seed','predictor_set'],suffixes=('_prior','_new'),validate='one_to_one')
        if len(overlap)!=len(prior_maps) or not overlap.mapping_file_sha256_prior.eq(overlap.mapping_file_sha256_new).all():
            raise ValueError('历史校准映射变更或缺失')
        audit=pd.read_csv(STAGE/'exp5/calibration_convergence_audit.csv.gz')
        if len(audit)!=250 or not audit.coefficient_reproduced.all():raise ValueError('校准系数或收敛审计不完整')
        probability_audit=pd.read_csv(STAGE/'exp5/calibration_probability_audit.csv.gz')
        if len(probability_audit)!=500 or not probability_audit.finite.all():raise ValueError('校准概率含非有限值或审计不完整')
        for r in maps.itertuples():
            if file_hash(STAGE/r.mapping_path)!=r.mapping_file_sha256:raise ValueError('映射 SHA 不匹配')
        original=pd.read_csv(BASE/'exp5/hospital_eligibility.csv')
        included=contrasts.loc[(contrasts.dataset=='eicu')&(contrasts.scope=='hospital')&(contrasts.variant=='source_calibrated')&(contrasts.model==spec['model_scope'][0])&(contrasts.seed==spec['seeds'][0])]
        actual=included.groupby('task').eligible_hospital_reference.sum().astype(int)
        expected=original.loc[original.window_h.eq(24)].groupby('task').eligible.sum().astype(int)
        if not actual.equals(expected):raise ValueError(f'任务医院资格不一致: {actual.to_dict()} / {expected.to_dict()}')
        strict_actual=included.groupby('task').sensitivity_eligible_reference.sum().astype(int)
        strict_expected=original.loc[original.window_h.eq(24)].groupby('task').sensitivity_eligible.sum().astype(int)
        if not strict_actual.equals(strict_expected):raise ValueError('各任务严格医院资格不一致')
    except Exception as exc:errors.append(f'统计口径: {exc!r}')
    # 将新增拟合写入正式模型注册表，保留原有主网格和 20 个已验证专项模型。
    try:
        old_registry=pd.read_csv(BASE/'model_registry.csv.gz')
        new_rows=[]
        fields=old_registry.columns.tolist()
        for r in plan.itertuples():
            if r.enhanced_action=='reuse_prior_verified':continue
            cell=enhanced_cell(STAGE,r.task,r.model,int(r.window_h),int(r.seed),r.predictor_set)
            manifest=json.loads((cell/'manifest.json').read_text())
            new_rows.append({key:manifest.get(key) for key in fields})
        registry=pd.concat([old_registry,pd.DataFrame(new_rows)],ignore_index=True)
        if len(registry)!=2750 or registry.duplicated(['task','model','window_h','seed','state_representation','predictor_set']).any():
            raise ValueError('正式风险模型注册表不完整或重复')
        atomic_csv(STAGE/'model_registry.csv.gz',registry)
        map_table=pd.read_csv(STAGE/'exp5/calibration_maps.csv.gz')
        plan['enhanced_actual']=np.where(plan.enhanced_action.eq('reuse_prior_verified'),'verified_prior_fit','new_fit')
        plan['calibration_actual']=[map_table.loc[(map_table.task==r.task)&(map_table.model==r.model)&(map_table.seed==r.seed)&(map_table.predictor_set==r.predictor_set),'source'].iloc[0] for r in plan.itertuples()]
        plan['status']='complete' if not errors else 'validation_failed'
        atomic_csv(STAGE/'specialty_plan.csv.gz',plan)
    except Exception as exc:errors.append(f'注册表或执行记录: {exc!r}')
    import subprocess
    changed=subprocess.check_output(['git','status','--short','--','fig'],cwd=ROOT,text=True).strip()
    if changed:errors.append('fig/ 有本轮改动: '+changed)
    paths=[STAGE/k for k in tables]
    paths += [STAGE/'analysis_protocol.json',STAGE/'specialty_plan.csv.gz',STAGE/'model_registry.csv.gz',STAGE/'specialty_test_report.json']
    sha={str(p.relative_to(STAGE)):file_hash(p) for p in paths if p.is_file()}
    atomic_json(STAGE/'specialty_result_sha256.json',sha)
    published_path=lambda path:str((BASE/path.relative_to(STAGE)).relative_to(ROOT))
    artifacts={}
    for r in plan.itertuples():
        task,model,window,seed,ps=r.task,r.model,int(r.window_h),int(r.seed),r.predictor_set
        if r.enhanced_action!='reuse_prior_verified':
            cell=enhanced_cell(STAGE,task,model,window,seed,ps)
            for name in ('manifest.json','model.joblib','transformer.joblib','internal_predictions.csv.gz'):
                path=cell/name
                if path.is_file():artifacts[published_path(path)]=file_hash(path)
        mp=mapping_path(STAGE,task,model,window,seed,ps)
        for path in [mp,*[mp.parent/f'{ps}_{dataset}_predictions.csv.gz' for dataset in ('mimic_iv','eicu')]]:
            if path.is_file():artifacts[published_path(path)]=file_hash(path)
    artifacts.update({published_path(path):file_hash(path) for path in paths if path.is_file()})
    atomic_json(STAGE/'specialty_all_artifact_sha256.json',artifacts)
    report={'status':'complete' if not errors else 'failed','analysis_id':spec['analysis_id'],
            'plan_configs':len(plan),'enhanced_new_planned':int(plan.enhanced_action.ne('reuse_prior_verified').sum()),
            'enhanced_reused_planned':int(plan.enhanced_action.eq('reuse_prior_verified').sum()),
            'calibration_new_planned':int(plan.calibration_action.eq('fit_new').sum()),
            'calibration_reused_planned':int(plan.calibration_action.eq('reuse_verified').sum()),
            'main_model_count':2500,'external_main_prediction_count':2500,'enhanced_total':250,
            'risk_model_total':2750,'calibration_map_total':250,'fig_changed':bool(changed),'errors':errors}
    atomic_json(STAGE/'specialty_validation_report.json',report)
    if errors:raise ValueError(f'专项验证失败 {len(errors)} 项: {errors[:5]}')
    print('validation complete',json.dumps(report,ensure_ascii=False),flush=True)

def published_no_op():
    release_path=BASE/'formal_release_manifest.json'
    if not release_path.is_file():return False
    release=json.loads(release_path.read_text())
    if not release.get('specialty_analysis_id'):return False
    frozen=json.loads((BASE/'analysis_protocol.json').read_text())
    staged_protocol=STAGE/'analysis_protocol.json'
    if staged_protocol.is_file() and json.loads(staged_protocol.read_text())!=frozen:
        raise ValueError('待发布 staging 协议与当前正式发布身份冲突')
    from scripts.repair_closeout import inspect_published
    report=inspect_published(BASE)
    if report['analysis_id']!=release['specialty_analysis_id']:
        raise ValueError('当前发布身份校验失败')
    print('already_published',report['analysis_id'],flush=True)
    return True

def promote(workers):
    if published_no_op():return
    report=json.loads((STAGE/'specialty_validation_report.json').read_text())
    if report['status']!='complete':raise ValueError('验证报告未通过')
    plan=pd.read_csv(STAGE/'specialty_plan.csv.gz')
    moves=[]
    for r in plan.itertuples():
        task,model,window,seed,ps=r.task,r.model,int(r.window_h),int(r.seed),r.predictor_set
        if r.enhanced_action!='reuse_prior_verified':
            moves.append((enhanced_cell(STAGE,task,model,window,seed,ps),enhanced_cell(BASE,task,model,window,seed,ps)))
        moves.append((mapping_path(STAGE,task,model,window,seed,ps),mapping_path(BASE,task,model,window,seed,ps)))
        for dataset in ('mimic_iv','eicu'):
            source=mapping_path(STAGE,task,model,window,seed,ps).parent/f'{ps}_{dataset}_predictions.csv.gz'
            target=mapping_path(BASE,task,model,window,seed,ps).parent/source.name
            moves.append((source,target))
    for group,names in {'exp2':['state_control_metrics.csv.gz','state_control_contrasts.csv.gz','state_control_summary.csv.gz','state_control_model_refs.csv.gz','state_control_task_coverage.csv.gz'],
                        'exp5':['probability_metrics.csv.gz','probability_contrasts.csv.gz','probability_summary.csv.gz','calibration_maps.csv.gz','calibration_metrics.csv.gz','calibration_bins.csv.gz','calibration_summary.csv.gz','calibration_convergence_audit.csv.gz','calibration_probability_audit.csv.gz']}.items():
        moves += [(STAGE/group/name,BASE/group/name) for name in names]
    for name in ('analysis_protocol.json','specialty_plan.csv.gz','model_registry.csv.gz','specialty_validation_report.json','specialty_test_report.json','specialty_result_sha256.json','specialty_all_artifact_sha256.json','specialty_run_log.jsonl','specialty_expansion_report.md','specialty_public_evidence.zip','specialty_evidence_manifest.json'):
        moves.append((STAGE/name,BASE/name))
    backup=STAGE/'backup_before_promote';backup.mkdir(parents=True,exist_ok=True)
    metadata=(BASE/'validation_report.json',BASE/'formal_release_manifest.json')
    for dest in metadata:
        old=backup/dest.relative_to(BASE)
        old.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(dest,old)
    complete=[]
    try:
        for source,dest in moves:
            if not source.exists():raise FileNotFoundError(source)
            dest.parent.mkdir(parents=True,exist_ok=True)
            old=backup/dest.relative_to(BASE)
            existed=dest.exists()
            if existed:old.parent.mkdir(parents=True,exist_ok=True);os.replace(dest,old)
            try:os.replace(source,dest)
            except Exception:
                if existed:os.replace(old,dest)
                raise
            complete.append((source,dest,old,existed))
        old_validation=json.loads((BASE/'validation_report.json').read_text())
        old_validation['models_complete']=2750
        old_validation['models_expected']=2750
        old_validation['fit_sources']={'new_fit':2750}
        old_validation['external_complete']=2500
        old_validation['external_expected']=2500
        old_validation['specialty_expansion']=json.loads((BASE/'specialty_validation_report.json').read_text())
        old_validation['status']='complete'
        atomic_json(BASE/'validation_report.json',old_validation)
        release=json.loads((BASE/'formal_release_manifest.json').read_text())
        release['models_complete']=2750
        release['external_complete']=2500
        release['specialty_analysis_id']=report['analysis_id']
        release['specialty_validation_report']='outputs/specialty_validation_report.json'
        release['specialty_evidence']='outputs/specialty_public_evidence.zip'
        atomic_json(BASE/'formal_release_manifest.json',release)
    except BaseException:
        for source,dest,old,existed in reversed(complete):
            os.replace(dest,source)
            if existed:os.replace(old,dest)
        for dest in metadata:
            os.replace(backup/dest.relative_to(BASE),dest)
        raise
    shutil.rmtree(backup)
    print('promoted',len(moves),'specialty files/directories',flush=True)

def report_and_package(workers):
    import zipfile
    protocol,spec=load_protocol()
    validation=json.loads((STAGE/'specialty_validation_report.json').read_text())
    if validation['status']!='complete':raise ValueError('验证未通过，不能出正式报告')
    state=pd.read_csv(STAGE/'exp2/state_control_summary.csv.gz')
    state_metrics=pd.read_csv(STAGE/'exp2/state_control_metrics.csv.gz')
    prob=pd.read_csv(STAGE/'exp5/probability_summary.csv.gz')
    contrasts=pd.read_csv(STAGE/'exp5/probability_contrasts.csv.gz')
    cal=pd.read_csv(STAGE/'exp5/calibration_metrics.csv.gz')
    maps=pd.read_csv(STAGE/'exp5/calibration_maps.csv.gz')
    probability_audit=pd.read_csv(STAGE/'exp5/calibration_probability_audit.csv.gz')
    names={'icu_mortality':'ICU Death','inhosp_mortality':'Hospital Death','aki':'AKI','deterioration':'Deterioration','escalation':'Escalation'}
    model_names={'lr':'Logistic Regression','rf':'Random Forest','xgb':'XGBoost','lgbm':'LightGBM','mlp':'Multilayer Perceptron'}
    fmt=lambda x:'NA' if pd.isna(x) else f'{x:+.5f}'
    lines=['# 五任务五算法 24 h 专项正式扩展报告','',
           f"分析身份：`{spec['analysis_id']}`；原主网格协议身份：`{protocol['analysis_id']}`。五个种子为 42–46。",
           '', '## 范围与来源','',
           '- 原 2,500 个五任务×五算法×五时点×五种子×四输入组风险模型及 2,500 组 eICU 冻结推理保留。',
           '- 新增专项固定 24 h，两输入组为 Clinical State + Treatment 与 Full Model；增强状态仅增加截点前最新六项生命体征。',
           '- 状态增强的 250 个模型中，20 个校验复用、230 个新拟合；源验证集校准的 250 个映射中，20 个校验复用、230 个新拟合。校准对象是原主网格风险模型。',
           '- 外部 ICU Death 与 Hospital Death 为主要分析；AKI、Deterioration、Escalation 的外部标签仍为探索性代理。',
           '- 原有 10 条状态增强逐种子配置的五个点估计与历史正式结果完全一致；20 个复用校准映射的 SHA 逐个一致。',
           '', '## 状态增强：逐任务、逐算法','',
           '表中 Ref 为 Clinical State + Treatment，Full 为 Full Model；ΔGain = 增强后 Observation Gain − 增强前 Observation Gain。各值为五种子描述性均值，患者配对区间保存在逐种子对照表。','',
           '| 任务 | 算法 | 原 Ref AUROC | 原 Full AUROC | 增强 Ref AUROC | 增强 Full AUROC | 原 Gain | 增强 Gain | ΔGain |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for task,model in itertools.product(spec['task_scope'],spec['model_scope']):
        one=state_metrics.loc[(state_metrics.task==task)&(state_metrics.model==model)]
        get=lambda st,ps:one.loc[(one.state_representation==st)&(one.predictor_set==ps),'auroc'].mean()
        q=state.loc[(state.task==task)&(state.model==model)].iloc[0]
        lines.append(f"| {names[task]} | {model_names[model]} | {fmt(get('first_measurements','clinical_state_treatment'))} | {fmt(get('first_measurements','full_model'))} | {fmt(get('first_plus_latest','clinical_state_treatment'))} | {fmt(get('first_plus_latest','full_model'))} | {fmt(q.observation_gain_before)} | {fmt(q.observation_gain_after)} | {fmt(q.observation_gain_change)} |")
    lines += ['', '## 概率误差：内部、外部患者汇集与医院等权','',
              'Brier 改善 = Clinical State + Treatment 的 Brier − Full Model 的 Brier；正值表示 Full Model 总体概率误差较小。表中内部及外部患者汇集为五种子描述性均值，医院等权先跨种子、再跨合格医院。原始概率与源校准概率分开计算。','',
              '| 任务 | 算法 | 合格医院 | 内部原始 | 内部校准 | 外部汇集原始 | 外部汇集校准 | 医院等权原始 | 医院等权校准 |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for task,model in itertools.product(spec['task_scope'],spec['model_scope']):
        q=contrasts.loc[(contrasts.task==task)&(contrasts.model==model)]
        get=lambda dataset,scope,variant:q.loc[(q.dataset==dataset)&(q.scope==scope)&(q.variant==variant),'brier_improvement'].mean()
        h=prob.loc[(prob.task==task)&(prob.model==model)&(prob.scope=='hospital_equal_overall')]
        hr=h.loc[h.variant=='raw'].iloc[0];hc=h.loc[h.variant=='source_calibrated'].iloc[0]
        lines.append(f"| {names[task]} | {model_names[model]} | {int(hr.n_hospitals)} | {fmt(get('mimic_iv','pooled','raw'))} | {fmt(get('mimic_iv','pooled','source_calibrated'))} | {fmt(get('eicu','pooled','raw'))} | {fmt(get('eicu','pooled','source_calibrated'))} | {fmt(hr.brier_improvement)} | {fmt(hc.brier_improvement)} |")
    for title,dataset,scope in [('内部源测试集','mimic_iv','pooled'),('外部患者汇集','eicu','pooled'),('外部合格医院等权','eicu','hospital')]:
        lines += ['',f'### {title}：绝对 Brier 与配对差值','',
                  '| 任务 | 算法 | 原始 Ref | 原始 Full | 原始改善 | 校准 Ref | 校准 Full | 校准改善 |',
                  '|---|---|---:|---:|---:|---:|---:|---:|']
        subset=cal.loc[(cal.dataset==dataset)&(cal.scope==scope)&cal.variant.isin(['raw','source_calibrated'])].copy()
        if scope=='hospital':
            subset=subset.loc[subset.eligible_hospital]
            layer=subset.groupby(['task','model','hospital_id','predictor_set','variant'],as_index=False).brier.mean()
            agg=layer.groupby(['task','model','predictor_set','variant'],as_index=False).brier.mean()
        else:
            agg=subset.groupby(['task','model','predictor_set','variant'],as_index=False).brier.mean()
        for task,model in itertools.product(spec['task_scope'],spec['model_scope']):
            one=agg.loc[(agg.task==task)&(agg.model==model)]
            get=lambda ps,variant:one.loc[(one.predictor_set==ps)&(one.variant==variant),'brier'].iloc[0]
            rr=get('clinical_state_treatment','raw');rf=get('full_model','raw')
            cr=get('clinical_state_treatment','source_calibrated');cf=get('full_model','source_calibrated')
            lines.append(f'| {names[task]} | {model_names[model]} | {rr:.5f} | {rf:.5f} | {fmt(rr-rf)} | {cr:.5f} | {cf:.5f} | {fmt(cr-cf)} |')
    eligibility=pd.read_csv(BASE/'exp5/hospital_eligibility.csv')
    eligibility=eligibility.loc[eligibility.window_h.eq(24)]
    lines += ['', '## 各任务医院资格与不可评价记录','',
              '| 任务 | 有标签医院 | 主资格医院 | 严格资格医院 | 校准后逐院 AUROC 不可评价记录 |',
              '|---|---:|---:|---:|---:|']
    for task in spec['task_scope']:
        e=eligibility.loc[eligibility.task.eq(task)]
        invalid=cal.loc[(cal.dataset=='eicu')&(cal.scope=='hospital')&(cal.task==task)&(cal.variant=='source_calibrated')&(~cal.evaluable)]
        lines.append(f'| {names[task]} | {len(e)} | {int(e.eligible.sum())} | {int(e.sensitivity_eligible.sum())} | {len(invalid)} |')
    lines += ['', '逐院不可评价通常为单类别或空人群；这些行保留原因，不计作 AUROC 的零值。主资格外医院不进入医院等权主分析，但患者汇集指标仍按有标签患者评价。', '']
    changed_auroc=cal.loc[(cal.dataset=='eicu')&(cal.scope=='hospital')&(cal.eligible_hospital)&
                         (cal.variant=='source_calibrated')&cal.auroc_change_from_raw.abs().gt(1e-6)]
    lines += ['',f'主资格医院的源校准 AUROC 相对原始概率变化超过 1e-6 的逐配置记录共 {len(changed_auroc)} 条；按算法为 {changed_auroc.groupby("model").size().to_dict()}。最大绝对变化为 {changed_auroc.auroc_change_from_raw.abs().max():.5f}。这说明不能把源校准后的排序指标预先视为完全不变；具体裁剪与并列概率见概率审计表。','']
    lines += ['', '## 完整性与诊断','',
              f"- 状态模型指标 {len(state_metrics)} 条，逐种子配对对照 {len(pd.read_csv(STAGE/'exp2/state_control_contrasts.csv.gz'))} 条，五种子摘要 {len(state)} 条。",
              f"- 校准映射 {len(maps)} 个；负斜率 {int(maps.slope.lt(0).sum())} 个，收敛警告 {int(maps.convergence_warning.sum())} 个。500 份内部/外部概率中，进入裁剪范围的配置×患者概率记录数为 {int(probability_audit.n_clipped_low.sum()+probability_audit.n_clipped_high.sum())}，校准后按配置统计的唯一概率数损失合计 {int(probability_audit.n_unique_lost.sum())}；各配置见概率审计表。原始与校准 AUROC 差值按实际评价保存，不预设完全不变。",
              f"- 校准指标 {len(cal)} 条；校准分箱 {len(pd.read_csv(STAGE/'exp5/calibration_bins.csv.gz'))} 条；逐配置概率对照 {len(contrasts)} 条。",
              f"- 状态配对不可评价配置 {int(pd.read_csv(STAGE/'exp2/state_control_contrasts.csv.gz').evaluable.eq(False).sum())} 条；校准诊断无效状态和原因保留在指标表。",
              '- 五种子内部测试患者不完全相同，五种子摘要为描述性均值，不平均患者区间端点。医院总区间按医院等权 5,000 次重采样；区间只反映冻结模型与映射下的评价抽样，不覆盖训练不确定性。',
              '- 源验证集同时用于 XGBoost／LightGBM 的早停，该事实保留在映射元数据中；外部标签未用于校准映射拟合。',
              '- 逐任务、逐算法和逐医院区间未进行多重比较校正；不将所有正负点估计解释为普遍显著。',
              '', '## 正式产物','',
              '- 协议：`configs/analysis_protocol.json` 与 `outputs/analysis_protocol.json`。',
              '- 计划与执行：`outputs/specialty_plan.csv.gz`、`outputs/specialty_run_log.jsonl`、`outputs/model_registry.csv.gz`。',
              '- 状态增强：`outputs/exp2/state_control_metrics.csv.gz`、`state_control_contrasts.csv.gz`、`state_control_summary.csv.gz`、`state_control_model_refs.csv.gz`、`state_control_task_coverage.csv.gz`。',
              '- 概率与校准：`outputs/exp5/probability_*.csv.gz`、`calibration_*.csv.gz`；校准映射按 task/window/model/seed/input 归档，另有 `calibration_convergence_audit.csv.gz`。',
              '- 验证与散列：`outputs/specialty_validation_report.json`、`outputs/specialty_test_report.json`、`outputs/specialty_result_sha256.json`。',
              '', '原始数据、患者键、患者级概率与模型权重仅留本机，不进入公开证据 ZIP。','']
    path=STAGE/'specialty_expansion_report.md';path.write_text('\n'.join(lines))
    code_commit=os.popen('git rev-parse HEAD').read().strip()
    index={'analysis_id':spec['analysis_id'],'code_commit_at_packaging':code_commit,'files':{}}
    files=[PROTOCOL,ROOT/'scripts/specialty_expand.py',ROOT/'src/exp1/trainer.py',
           ROOT/'tests/test_specialty_expansion.py',ROOT/'docs/audit/result_schema.md',ROOT/'scripts/run_formal.py',STAGE/'specialty_plan.csv.gz',
           STAGE/'specialty_validation_report.json',STAGE/'specialty_test_report.json',STAGE/'specialty_result_sha256.json',STAGE/'specialty_all_artifact_sha256.json',
           STAGE/'model_registry.csv.gz',STAGE/'exp2/state_control_summary.csv.gz',
           STAGE/'exp5/probability_summary.csv.gz',STAGE/'exp5/calibration_summary.csv.gz',
           STAGE/'exp5/calibration_maps.csv.gz',path]
    archive=STAGE/'specialty_public_evidence.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for source in files:
            arc=str(Path('outputs')/source.relative_to(STAGE)) if source.is_relative_to(STAGE) else str(source.relative_to(ROOT))
            z.write(source,arc)
            index['files'][arc]={'sha256':file_hash(source),'bytes':source.stat().st_size}
        z.writestr('EVIDENCE_INDEX.json',json.dumps(index,ensure_ascii=False,indent=2)+'\n')
    if archive.stat().st_size>25*1024*1024:raise ValueError('证据 ZIP 超过 25 MiB')
    atomic_json(STAGE/'specialty_evidence_manifest.json',{'file':'outputs/specialty_public_evidence.zip','bytes':archive.stat().st_size,'sha256':file_hash(archive),'code_commit_at_packaging':code_commit})
    print('report and evidence',path,archive.stat().st_size,file_hash(archive),flush=True)

def audit_maps(workers):
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from src.exp5.calibration import _logit
    plan=pd.read_csv(STAGE/'specialty_plan.csv.gz')
    registry=pd.read_parquet(DATA/'split_registry.parquet')
    records=[]
    for i,r in enumerate(plan.itertuples(),1):
        task,model,window,seed,ps=r.task,r.model,int(r.window_h),int(r.seed),r.predictor_set
        path=mapping_path(STAGE,task,model,window,seed,ps)
        mapping=json.loads(path.read_text())
        cell=original_cell(task,model,window,seed,ps)
        frame=prepare_frame(DATA,task,window,'first_measurements')
        _,validation,_=split_frame(frame,registry,seed)
        y=validation[task].astype(int).to_numpy()
        fitted=joblib.load(cell/'model.joblib');transformer=joblib.load(cell/'transformer.joblib')
        p=np.asarray(fitted.predict_proba(transformer.transform(validation))).reshape(-1)
        estimator=LogisticRegression(C=1e6,solver='lbfgs',max_iter=1000)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always',ConvergenceWarning)
            estimator.fit(_logit(p),y)
        warning=any(issubclass(w.category,ConvergenceWarning) for w in caught)
        same=np.allclose([estimator.intercept_[0],estimator.coef_[0,0]],[mapping['intercept'],mapping['slope']],rtol=1e-8,atol=1e-8)
        records.append({'task':task,'model':model,'window_h':window,'seed':seed,'predictor_set':ps,
                        'state_representation':'first_measurements','fit_id':mapping['fit_id'],
                        'calibration_id':mapping['calibration_id'],'n_iter':int(estimator.n_iter_[0]),
                        'convergence_warning':warning,'converged':not warning,'coefficient_reproduced':bool(same),
                        'mapping_file_sha256':file_hash(path)})
        if i%25==0:print('map audit',i,'/',len(plan),flush=True)
    audit=pd.DataFrame(records)
    if not audit.coefficient_reproduced.all():raise ValueError('校准映射系数未复现')
    atomic_csv(STAGE/'exp5/calibration_convergence_audit.csv.gz',audit)
    maps=pd.read_csv(STAGE/'exp5/calibration_maps.csv.gz')
    maps=maps.drop(columns=[c for c in ('converged','n_iter','convergence_warning') if c in maps.columns])
    maps=maps.merge(audit[['task','model','window_h','seed','predictor_set','n_iter','converged','convergence_warning']],on=['task','model','window_h','seed','predictor_set'],validate='one_to_one')
    atomic_csv(STAGE/'exp5/calibration_maps.csv.gz',maps)
    print('map convergence audit',len(audit),'warnings',int(audit.convergence_warning.sum()),flush=True)

def probability_stage(workers):
    probability_evaluate(workers,pd.read_csv(STAGE/'exp5/calibration_metrics.csv.gz'))

def audit_probabilities(workers):
    _,spec=load_protocol()
    rows=[]
    for i,(task,model,window,seed,ps) in enumerate(state_cells(spec),1):
        for dataset in ('mimic_iv','eicu'):
            path=mapping_path(STAGE,task,model,window,seed,ps).parent/f'{ps}_{dataset}_predictions.csv.gz'
            d=pd.read_csv(path,usecols=['probability_raw','probability_calibrated'])
            raw=d.probability_raw.to_numpy(dtype=float);cal=d.probability_calibrated.to_numpy(dtype=float)
            valid=bool(np.isfinite(raw).all() and np.isfinite(cal).all())
            rows.append({'analysis_id':spec['analysis_id'],'task':task,'model':model,'window_h':window,'seed':seed,
                         'predictor_set':ps,'state_representation':'first_measurements','dataset':dataset,
                         'n':len(raw),'n_clipped_low':int((raw<=EPS).sum()),'n_clipped_high':int((raw>=1-EPS).sum()),
                         'n_unique_raw':int(np.unique(raw).size),'n_unique_calibrated':int(np.unique(cal).size),
                         'n_unique_lost':int(max(0,np.unique(raw).size-np.unique(cal).size)),
                         'finite':valid,'source_probability_sha256':file_hash(path)})
        if i%25==0:print('probability audit',i,'/',250,flush=True)
    audit=pd.DataFrame(rows)
    if len(audit)!=500 or not audit.finite.all():raise ValueError('校准概率审计不完整或有非有限值')
    atomic_csv(STAGE/'exp5/calibration_probability_audit.csv.gz',audit)
    print('probability audit complete',len(audit),'clipped',int(audit.n_clipped_low.sum()+audit.n_clipped_high.sum()),'unique lost',int(audit.n_unique_lost.sum()),flush=True)

def log_event(stage,status,error=''):
    STAGE.mkdir(parents=True,exist_ok=True)
    record={'utc':dt.datetime.now(dt.timezone.utc).isoformat(),'stage':stage,'status':status,'error':error,'command':' '.join(sys.argv),'code_commit':os.popen('git rev-parse HEAD').read().strip()}
    destination=BASE if stage=='promote' and status=='complete' and (BASE/'specialty_run_log.jsonl').is_file() else STAGE
    with (destination/'specialty_run_log.jsonl').open('a') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',required=True,choices=['plan','train','infer','state','calibrate','audit-maps','evaluate','probability','audit-probabilities','validate','report','promote'])
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    if args.stage=='promote' and published_no_op():return
    log_event(args.stage,'started')
    try:
        globals()[{'plan':'freeze_plan','train':'train','infer':'infer','state':'state_evaluate','calibrate':'calibrate','audit-maps':'audit_maps','evaluate':'calibration_evaluate','probability':'probability_stage','audit-probabilities':'audit_probabilities','validate':'validate','report':'report_and_package','promote':'promote'}[args.stage]](args.workers)
    except Exception as exc:
        log_event(args.stage,'failed',repr(exc));raise
    log_event(args.stage,'complete')

if __name__=='__main__':main()
