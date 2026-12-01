"""正式实验唯一总入口：prepare→plan→train→infer→evaluate→collect→validate。"""
from __future__ import annotations
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import argparse
import datetime
import hashlib
import subprocess
import traceback
import itertools
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import pandas as pd
import yaml
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from src.data.feature_groups import PREDICTOR_SETS
from src.exp1.trainer import MODELS,TASKS,WINDOWS,SEEDS,fit_group,group_dir,atomic_csv
from src.formal.splits import extend_frozen_registry, audit_legacy_conflicts, audit_split_impact
from src.formal.identity import file_hash

WORKER={}


def init_worker(config_path, data_root, output_root, protocol_path, registry_path):
    WORKER.update(config=yaml.safe_load(Path(config_path).read_text()),
                  data_root=Path(data_root), output_root=Path(output_root),
                  protocol=json.loads(Path(protocol_path).read_text()),
                  registry=pd.read_parquet(registry_path))


def fit_job(args):
    task,model,window_h,seed,state,predictor_set=args
    result=fit_group(WORKER['config'],WORKER['data_root'],WORKER['output_root'],WORKER['protocol'],
                     task,model,window_h,seed,state,predictor_set,WORKER['registry'])
    return (task,model,window_h,seed,state,predictor_set,result['fit_source'])


def internal_infer_job(args):
    task,model,window_h,seed,state,predictor_set=args
    result=fit_group(WORKER['config'],WORKER['data_root'],WORKER['output_root'],WORKER['protocol'],
                     task,model,window_h,seed,state,predictor_set,WORKER['registry'],action='infer')
    return (task,model,window_h,seed,state,predictor_set,result['prediction_id'])


def external_infer_job(args):
    from src.exp5.external_validation import infer_group
    task,model,window_h,seed,predictor_set=args
    result=infer_group(WORKER['data_root'],WORKER['output_root'],WORKER['protocol'],
                       task,model,window_h,seed,predictor_set)
    return (task,model,window_h,seed,predictor_set,result['source'])


def jobs():
    for task,model,window,seed,predictor_set in itertools.product(TASKS,MODELS,WINDOWS,SEEDS,PREDICTOR_SETS):
        yield task,model,window,seed,'first_measurements',predictor_set
    for model,seed,predictor_set in itertools.product(('lr','lgbm'),SEEDS,('clinical_state_treatment','full_model')):
        yield 'inhosp_mortality',model,24,seed,'first_plus_latest',predictor_set



def _audit_frozen_splits(previous_root:Path,data_root:Path,registry:pd.DataFrame,output_root:Path):
    old_registry=pd.read_parquet(previous_root/'split_registry.parquet')
    old_keys=old_registry[['subject_id','seed','split']]
    changed=old_keys.merge(registry[['subject_id','seed','split']],on=['subject_id','seed'],
        suffixes=('_old','_new'),validate='one_to_one')
    conflicts=changed.loc[changed.split_old.ne(changed.split_new)]
    if len(changed)!=len(old_keys) or len(conflicts):
        raise ValueError(f'Previously frozen patient assignment changed: {len(conflicts)}')
    pd.DataFrame([{'old_rows':len(old_keys),'shared_rows':len(changed),
                   'conflicts':len(conflicts),'rule':'frozen registry preserved exactly'}]).to_csv(
        output_root/'legacy_split_conflicts.csv',index=False)
    rows=[]
    for window in WINDOWS:
        old=pd.read_parquet(previous_root/f'mimic_iv_{window}h.parquet')
        new=pd.read_parquet(data_root/f'mimic_iv_{window}h.parquet')
        for task in TASKS:
            for seed in SEEDS:
                old_key=old_registry.loc[old_registry.seed.eq(seed),['subject_id','split']]
                new_key=registry.loc[registry.seed.eq(seed),['subject_id','split']]
                a=old.merge(old_key,on='subject_id',validate='one_to_one')
                b=new.merge(new_key,on='subject_id',validate='one_to_one')
                record={'task':task,'window_h':window,'seed':seed,
                        'n_old_unknown':int(a[task].isna().sum()),
                        'n_new_unknown':int(b[task].isna().sum())}
                for split in ('train','validation','test'):
                    for label,frame in (('old',a),('new',b)):
                        part=frame.loc[frame.split.eq(split)&frame[task].notna()]
                        record[f'n_{label}_{split}']=len(part)
                        record[f'positive_{label}_{split}']=int(part[task].sum())
                rows.append(record)
    pd.DataFrame(rows).to_csv(output_root/'split_impact.csv',index=False)


def prepare(data_root:Path, output_root:Path):
    from src.formal.release_guard import check_legacy_write
    check_legacy_write(output_root, '旧数据准备', published_only=True)
    from src.exp2.clinical_state import build as build_state
    from src.exp2.diagnosis_timing import build as build_diagnosis
    from src.formal.splits import split_frame
    from src.formal.identity import canonical_hash
    protocol=json.loads((output_root/'analysis_protocol.json').read_text())
    fig_manifest=output_root/'fig_checksum_before.txt'
    if not fig_manifest.exists():
        tracked=subprocess.check_output(['git','ls-files','fig'],cwd=ROOT,text=True).splitlines()
        lines=[f'{file_hash(ROOT/name)}  {name}' for name in tracked if (ROOT/name).is_file()]
        fig_manifest.parent.mkdir(parents=True,exist_ok=True)
        fig_manifest.write_text('\n'.join(lines)+'\n')
    from src.formal.data_audit import verify_stage_data
    verification=verify_stage_data(ROOT,data_root)
    (output_root/'stage_data_verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n')
    age_audit=output_root/'age_correction_audit.json'
    if not age_audit.exists():
        shutil.copy2(ROOT/'outputs/age_correction_audit.json',age_audit)
    registry=extend_frozen_registry(ROOT/'data/processed/split_registry.parquet',
                           data_root/'mimic_iv_3h.parquet',data_root/'split_registry.parquet')
    _audit_frozen_splits(ROOT/'data/processed',data_root,registry,output_root)
    state_path=data_root/'mimic_iv_clinical_state.parquet'
    state_manifest=data_root/'mimic_iv_clinical_state_manifest.json'
    state_identity = json.loads(state_manifest.read_text()) if state_manifest.is_file() else {}
    state_cohort_sha = {str(window): file_hash(data_root/f'mimic_iv_{window}h.parquet')
                        for window in WINDOWS}
    if (state_path.is_file() and
        file_hash(state_path)==state_identity.get('sha256') and
        file_hash(data_root/'cache_mimic/chartevents/manifest.json') ==
            state_identity.get('source_cache_manifest_sha256') and
        state_identity.get('cohort_sha256') == state_cohort_sha):
        state=pd.read_parquet(state_path)
        print('verified existing latest-vitals side table',len(state),flush=True)
    else:
        build_state(data_root)
        state=pd.read_parquet(state_path)
    coverage=[]
    for window in WINDOWS:
        subset=state.loc[state.window_h.eq(window)]
        cohort=pd.read_parquet(data_root / f'mimic_iv_{window}h.parquet',columns=['stay_id'])
        if len(subset)!=len(cohort) or set(subset.stay_id)!=set(cohort.stay_id):
            raise ValueError(f'{window}h 最新状态侧表与队列不一致')
        for vital in ('hr','sbp','dbp','temp','rr','spo2'):
            observed=subset[f'{vital}_observed'].fillna(False).astype(bool)
            available=pd.to_datetime(subset.loc[observed,f'{vital}_available_time'])
            chart=pd.to_datetime(subset.loc[observed,f'{vital}_charttime'])
            cutoff=pd.to_datetime(subset.loc[observed,'prediction_cutoff'])
            if (available>=cutoff).any() or (chart>available).any():
                raise ValueError(f'{window}h {vital} 最新状态违反截点可用性')
            coverage.append({'window_h':window,'vital':vital,'n':len(subset),
                             'n_observed':int(observed.sum()),'coverage':float(observed.mean())})
    (output_root/'exp2').mkdir(parents=True,exist_ok=True)
    pd.DataFrame(coverage).to_csv(output_root/'exp2/state_control_coverage.csv',index=False)
    diagnosis_path=data_root/'eicu_diagnosis_timing.parquet'
    diagnosis_manifest=data_root/'eicu_diagnosis_timing_manifest.json'
    diagnosis_identity = json.loads(diagnosis_manifest.read_text()) if diagnosis_manifest.is_file() else {}
    diagnosis_cohort_sha = {str(window):file_hash(data_root/f'eicu_{window}h.parquet')
                            for window in WINDOWS}
    diagnosis_raw = ROOT/'data/raw/eicu/eicu-collaborative-research-database-2.0'
    diagnosis_raw_sha = {name:file_hash(diagnosis_raw/f'{name}.csv.gz')
                         for name in ('diagnosis','admissionDx')}
    if (diagnosis_path.is_file() and
        file_hash(diagnosis_path)==diagnosis_identity.get('sha256') and
        diagnosis_identity.get('cohort_sha256') == diagnosis_cohort_sha and
        diagnosis_identity.get('raw_sha256') == diagnosis_raw_sha):
        print('verified existing diagnosis-timing side table',flush=True)
    else:
        build_diagnosis(data_root)
    impact=[]
    for dataset in ('mimic_iv','eicu'):
        for window in WINDOWS:
            old=pd.read_parquet(ROOT/f'data/processed/{dataset}_{window}h.parquet')
            new=pd.read_parquet(data_root/f'{dataset}_{window}h.parquet')
            old_ids=set(old.stay_id)
            new_ids=set(new.stay_id)
            for task in TASKS:
                known=new[task].notna()
                impact.append({'dataset':dataset,'window_h':window,'task':task,
                               'n_old':len(old),'n_new':len(new),'new_stays':len(new_ids-old_ids),
                               'removed_stays':len(old_ids-new_ids),
                               'old_positive':int(old[task].sum()),
                               'new_known':int(known.sum()),'new_unknown':int((~known).sum()),
                               'new_positive':int(new.loc[known,task].sum())})
    from src.formal.data_audit import riskset_audit, feature_impact, repair_data_impact
    riskset_audit(ROOT,data_root,output_root/'riskset_audit.csv')
    feature_impact(ROOT,data_root,output_root/'feature_impact.csv')
    repair_data_impact(ROOT,data_root,output_root/'repair_data_impact.csv')
    report=output_root/'data_impact.csv'
    report.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(impact).to_csv(report,index=False)
    reason={
        'mimic_iv':{
            'icu_mortality':'住院死亡标记为 1，但死亡时间缺失或与住院出科边界冲突',
            'inhosp_mortality':'住院死亡标记为 1，但死亡时间缺失或与住院出科边界冲突',
            'aki':'截点前肌酐基线缺失、后续肌酐缺失，或阴性病例 48 小时随访不足',
            'deterioration':'截点前后 GCS 或 MAP 记录不足，或阴性病例 24 小时 ICU 随访不足',
            'escalation':'未记录升阶治疗且 ICU 随访不足 24 小时'},
        'eicu':{
            'icu_mortality':'ICU 出科状态缺失或无法识别',
            'inhosp_mortality':'住院出科状态缺失或无法识别，或住院出科偏移不在预测截点之后',
            'aki':'missing pre-cutoff creatinine, missing follow-up creatinine, or incomplete negative 48h ICU follow-up',
            'deterioration':'截点前后 MAP 记录不足，或阴性病例 24 小时 ICU 随访不足；外部仅 MAP 代理',
            'escalation':'未见可识别的新升压药输注或有创通气记录且 ICU 随访不足 24 小时；外部为事件代理'}}
    endpoint_definition={
        'mimic_iv':{
            'icu_mortality':'截点后至 ICU 出科前有精确院内死亡时间',
            'inhosp_mortality':'截点后至本次住院出科前有精确院内死亡时间',
            'aki':'截点前最后可用肌酐为基线，后续 48 小时上升 ≥0.3 mg/dL 或 ≥1.5 倍',
            'deterioration':'后续 24 小时完整同时间 GCS 评估较截点前下降 ≥3 分，或 MAP 从截点前中位数 ≥70 降至 <65；非脓毒症诊断',
            'escalation':'后续 24 小时出现新血管活性药输入或机械通气操作'},
        'eicu':{
            'icu_mortality':'截点后 ICU 出科状态为 Expired',
            'inhosp_mortality':'截点后住院出科状态为 Expired',
            'aki':'截点前最后可用肌酐为基线，后续 48 小时上升 ≥0.3 mg/dL 或 ≥1.5 倍；探索性',
            'deterioration':'后续 24 小时 MAP 从截点前中位数 ≥70 降至 <65；仅 MAP 代理，探索性',
            'escalation':'后续 24 小时新升压药输注、有创气道明确的通气起始，或有创通气 treatment 事件；源记录无法完整重建连续治疗 episode，探索性'}}
    eligibility=[]
    unknown_reasons=[]
    for dataset in ('mimic_iv','eicu'):
        for window in WINDOWS:
            cohort=pd.read_parquet(data_root/f'{dataset}_{window}h.parquet')
            for task in TASKS:
                known=cohort[task].notna()
                eligibility.append({'dataset':dataset,'window_h':window,'task':task,
                                    'endpoint_version':protocol['endpoint_version'],
                                    'definition':endpoint_definition[dataset][task],
                                    'n_risk_set':len(cohort),'n_known':int(known.sum()),
                                    'n_unknown':int((~known).sum()),
                                    'n_positive':int(cohort.loc[known,task].sum()),
                                    'n_negative':int(known.sum()-cohort.loc[known,task].sum()),
                                    'unknown_reason_categories':reason[dataset][task]})
                if task+'_unknown_reason' not in cohort:
                    raise ValueError(f'{dataset}/{window}h missing unknown reason for {task}')
                cause=cohort.loc[~known,task+'_unknown_reason'].fillna('unclassified').value_counts()
                if int(cause.sum())!=int((~known).sum()):
                    raise ValueError('unknown reason counts do not reconcile')
                unknown_reasons.extend({'dataset':dataset,'window_h':window,'task':task,
                    'unknown_reason':name,'n_unknown':int(count),
                    'priority_rule':'single first applicable reason according to endpoint extractor'}
                    for name,count in cause.items())
    pd.DataFrame(eligibility).to_csv(output_root/'endpoint_eligibility.csv',index=False)
    pd.DataFrame(unknown_reasons).to_csv(output_root/'unknown_reason_summary.csv',index=False)
    source={'protocol_id':protocol['protocol_id'],'processed':{},'raw':{},'event_caches':{},'static_raw_inputs':{},'dictionaries':{}}
    for path in sorted(data_root.glob('*.parquet')):
        source['processed'][path.name]={'sha256':file_hash(path),'bytes':path.stat().st_size}
    for cache in ('cache_mimic','cache_eicu'):
        for manifest in sorted((data_root/cache).glob('*/manifest.json')):
            source['event_caches'][f'{cache}/{manifest.parent.name}']={
                'manifest_sha256':file_hash(manifest),
                'identity':json.loads(manifest.read_text())}
    for dataset, path in {'mimic_iv':ROOT/'data/raw/mimic_iv/mimic-iv-2.2/SHA256SUMS.txt',
                          'eicu':ROOT/'data/raw/eicu/eicu-collaborative-research-database-2.0/SHA256SUMS.txt'}.items():
        source['raw'][dataset]={'checksum_manifest':str(path.relative_to(ROOT)),
                                'checksum_manifest_sha256':file_hash(path),
                                'individual_archive_sha256_verified':False}
    static_inputs=(
        'data/raw/mimic_iv/mimic-iv-2.2/icu/icustays.csv.gz',
        'data/raw/mimic_iv/mimic-iv-2.2/hosp/patients.csv.gz',
        'data/raw/mimic_iv/mimic-iv-2.2/hosp/admissions.csv.gz',
        'data/raw/mimic_iv/mimic-iv-2.2/hosp/poe.csv.gz',
        'data/raw/eicu/eicu-collaborative-research-database-2.0/patient.csv.gz',
        'data/raw/eicu/eicu-collaborative-research-database-2.0/diagnosis.csv.gz',
        'data/raw/eicu/eicu-collaborative-research-database-2.0/admissionDx.csv.gz',
    )
    for relative in static_inputs:
        path=ROOT/relative
        source['static_raw_inputs'][relative]={'sha256':file_hash(path),'bytes':path.stat().st_size}
    for relative in ('data/raw/mimic_iv/mimic-iv-2.2/icu/d_items.csv.gz',
                     'data/raw/mimic_iv/mimic-iv-2.2/hosp/d_labitems.csv.gz'):
        source['dictionaries'][relative]={'sha256':file_hash(ROOT/relative)}
    (output_root/'data_source_manifest.json').write_text(json.dumps(source,ensure_ascii=False,indent=2)+'\n')
    print('prepared',len(registry),'split rows',len(impact),'impact rows',flush=True)


def plan(config_path,data_root,output_root,protocol_path,registry_path):
    from src.formal.release_guard import check_legacy_write
    check_legacy_write(output_root, '旧训练计划', published_only=True)
    from src.data.feature_groups import features_for
    init_worker(config_path,data_root,output_root,protocol_path,registry_path)
    counts={}
    rows=[]
    unknown={(task,window):int(pd.read_parquet(data_root/f'mimic_iv_{window}h.parquet',
        columns=[task])[task].isna().sum()) for task,window in itertools.product(TASKS,WINDOWS)}
    for task,model,window_h,seed,state,predictor_set in jobs():
        result=fit_group(WORKER['config'],WORKER['data_root'],WORKER['output_root'],
                         WORKER['protocol'],task,model,window_h,seed,state,predictor_set,
                         WORKER['registry'],action='plan')
        key=(result['fit_action'],result['prediction_action'])
        counts[key]=counts.get(key,0)+1
        old=group_dir(ROOT/'outputs',task,model,window_h,seed,state,predictor_set)/'manifest.json'
        previous=json.loads(old.read_text()) if old.exists() else {}
        reasons=[]
        if previous.get('fit_id')!=result['fit_id']:
            reasons.append('field_or_endpoint_or_patient_or_implementation_changed')
        if result['fit_action']=='retrain':reasons.append('staging_fit_not_verified')
        rows.append({'task':task,'model':model,'window_h':window_h,'seed':seed,
            'state_representation':state,'predictor_set':predictor_set,
            'features_json':json.dumps(result['features']),
            'n_train':result['n_train'],'n_validation':result['n_validation'],
            'n_test':result['n_test'],'n_unknown':unknown[(task,window_h)],
            'positive_train':result['positive_train'],
            'positive_validation':result['positive_validation'],
            'positive_test':result['positive_test'],
            'old_fit_id':previous.get('fit_id',''),
            'expected_fit_id':result['fit_id'],
            'expected_prediction_id':result['prediction_id'],
            'expected_evaluation_id':result['evaluation_id'],
            'fit_action':result['fit_action'],
            'internal_prediction_action':result['prediction_action'],
            'external_prediction_action':'reinfer' if state=='first_measurements' else 'not_applicable',
            'reason':';'.join(reasons),'issues':'A,B,C,D,E,vital_count,GCS,Escalation',
            'status':'planned','artifact_path':str(group_dir(ROOT/'outputs',task,model,window_h,seed,state,predictor_set)),
            'staging_artifact_path':str(result['cell'])})
    table=pd.DataFrame(rows)
    if len(table)!=2520 or table.duplicated(['task','model','window_h','seed','state_representation','predictor_set']).any():
        raise ValueError('Formal execution plan incomplete or duplicated')
    atomic_csv(output_root/'retrain_plan.csv.gz',table)
    print('plan',counts,flush=True)
    return counts


def parallel_stage(action, config_path,data_root,output_root,protocol_path,registry_path,workers):
    from src.formal.release_guard import check_legacy_write
    check_legacy_write(output_root, '旧训练或推理阶段', published_only=True)
    initargs=(str(config_path),str(data_root),str(output_root),str(protocol_path),str(registry_path))
    def execute(label,items,function):
        done=0
        with ProcessPoolExecutor(max_workers=workers,initializer=init_worker,initargs=initargs) as pool:
            future={pool.submit(function,item):item for item in items}
            try:
                for completed in as_completed(future):
                    item=future[completed]
                    try:result=completed.result()
                    except Exception as exc:
                        print('FAILED',label,item,repr(exc),flush=True)
                        raise
                    done+=1
                    if done%10==0 or done==len(items):
                        print(label,'complete',done,'remaining',len(items)-done,'latest',result,flush=True)
            except BaseException:
                for pending in future:pending.cancel()
                pool.shutdown(wait=True,cancel_futures=True)
                raise
    if action=='train':
        execute('train',list(jobs()),fit_job)
    elif action in ('infer','infer-internal','infer-external'):
        all_jobs=list(jobs())
        if action in ('infer','infer-internal'):
            execute('internal-infer',all_jobs,internal_infer_job)
        if action in ('infer','infer-external'):
            external=[(*j[:4],j[5]) for j in all_jobs if j[4]=='first_measurements']
            execute('external-infer',external,external_infer_job)
    else:raise ValueError(action)


def evaluate(output_root:Path,data_root:Path,protocol:dict,workers:int=8,
             from_step:str='exp1',to_step:str='state'):
    from src.exp1.collect import collect as exp1
    from src.exp2.evaluate import collect as exp2
    from src.exp2.diagnosis_strata import collect as diagnosis
    from src.exp4.age_transfer import collect as exp4
    from src.exp5.collect import collect as exp5
    from src.exp2.state_control import collect as state
    from src.exp5.calibration import evaluate_maps
    steps=('exp1','matching','matched','hospital','diagnosis','age','state')
    if from_step not in steps or to_step not in steps:
        raise ValueError(f'未知评价阶段: {from_step}..{to_step}')
    start=steps.index(from_step)
    end=steps.index(to_step)
    if end < start:
        raise ValueError(f'评价终点早于起点: {from_step}..{to_step}')
    from src.formal.release_guard import check_legacy_write
    check_legacy_write(output_root, f'评价 {from_step}→{to_step} 写入正式目录', published_only=True)
    if start <= 3 <= end or start <= 6 <= end:
        check_legacy_write(output_root, f'评价 {from_step}→{to_step}', protocol)
    requirements={
        'matching':('exp1/model_metrics.csv.gz','exp1/gain_metrics.csv.gz'),
        'matched':('exp2/matched_pairs.csv.gz','exp2/balance.csv'),
        'hospital':('exp2/matched_metrics.csv.gz','exp2/matched_contrasts.csv.gz'),
        'diagnosis':('exp5/hospital_metrics.csv.gz',),
        'age':('exp2/diagnosis_metrics.csv.gz',),
        'state':('exp4/age_metrics.csv.gz',),
    }
    for step_index in range(start):
        for relative in requirements.get(steps[step_index+1],()):
            if not (output_root/relative).is_file():
                raise FileNotFoundError(f'评价续跑缺少上游产物: {relative}')
    if start<=0<=end:
        print('exp1',exp1(output_root,protocol,workers=workers),flush=True)
    if start<=1<=end:
        for name in ('matched_pairs.csv.gz','balance.csv','matching_side.csv.gz','matching_protocol.json'):
            if not (output_root/'exp2'/name).is_file():
                raise FileNotFoundError(f'显式 match 阶段尚未完成: {name}')
    if start<=2<=end:
        print('exp2 matching',exp2(output_root,data_root,protocol,workers=workers),flush=True)
    if start<=3<=end:
        print('exp5',exp5(output_root,protocol,workers=workers),flush=True)
    if start<=4<=end:
        print('exp2 diagnosis',diagnosis(output_root,data_root,protocol,workers=workers),flush=True)
    if start<=5<=end:
        print('exp4',exp4(output_root,protocol,workers=workers),flush=True)
    if start<=6<=end:
        print('exp2 state',state(output_root,protocol),flush=True)
        print('calibration evaluation',evaluate_maps(output_root),flush=True)


def collect(output_root:Path,protocol:dict):
    from src.formal.release_guard import check_legacy_write
    check_legacy_write(output_root, '旧分组统计', published_only=True)
    from src.exp3.grouping import collect as exp3
    print('exp3',exp3(output_root,protocol),flush=True)


def validate(data_root:Path,output_root:Path,protocol:dict):
    from src.formal.release_guard import check_legacy_write
    check_legacy_write(output_root, '旧验收与登记表重建', protocol)
    from src.exp1.trainer import group_dir, atomic_csv
    failures=[]
    count=0
    fit_sources={}
    external_sources={}
    registry_rows=[]
    for task,model,window,seed,state,predictor_set in jobs():
        cell=group_dir(output_root,task,model,window,seed,state,predictor_set)
        try:
            manifest=json.loads((cell/'manifest.json').read_text())
            for name,key in [('model.joblib','model_sha256'),('transformer.joblib','transformer_sha256'),
                             ('internal_predictions.csv.gz','prediction_sha256')]:
                if file_hash(cell/name)!=manifest[key]:
                    raise ValueError(name+' SHA mismatch')
            if manifest['status']!='complete' or manifest['analysis_id']!=protocol['analysis_id']:
                raise ValueError('manifest incomplete')
            count+=1
            source=manifest.get('fit_source','missing')
            fit_sources[source]=fit_sources.get(source,0)+1
            registry_rows.append({key:manifest.get(key) for key in ('task','model','window_h','seed','state_representation','predictor_set','fit_id','prediction_id','evaluation_id','cohort_id','split_id','endpoint_version','analysis_id','fit_source','n_train','n_validation','n_test','n_positive_test','model_sha256','transformer_sha256','prediction_sha256')})
        except Exception as exc:
            failures.append({'cell':str(cell),'error':repr(exc)})
    required={'exp1':['model_metrics.csv.gz','gain_metrics.csv.gz','config_summary.csv.gz'],
              'exp2':['balance.csv','matched_task_balance.csv.gz','matched_task_balance_covariates.csv.gz','matched_metrics.csv.gz','matched_contrasts.csv.gz','state_control_metrics.csv.gz','state_control_contrasts.csv.gz','state_control_summary.csv.gz','state_control_coverage.csv','context_metrics.csv.gz','diagnosis_metrics.csv.gz'],
              'exp3':['gain_components.csv.gz','transfer_components.csv.gz','transfer_summary.csv.gz'],
              'exp4':['age_metrics.csv.gz','age_contrasts.csv.gz','age_transfer_contrasts.csv.gz','age_gap_summary.csv.gz','age_transfer_summary.csv.gz','age_eligibility.csv'],
              'exp5':['hospital_metrics.csv.gz','hospital_reversal.csv.gz','hospital_summary.csv.gz','hospital_eligibility.csv','probability_metrics.csv.gz','probability_contrasts.csv.gz','probability_summary.csv.gz','calibration_maps.csv.gz','calibration_metrics.csv.gz','calibration_bins.csv.gz','calibration_summary.csv.gz']}
    external_count=0
    for task,model,window,seed,state,predictor_set in jobs():
        if state!='first_measurements':
            continue
        cell=group_dir(output_root,task,model,window,seed,state,predictor_set)
        try:
            manifest=json.loads((cell/'external_manifest.json').read_text())
            internal=json.loads((cell/'manifest.json').read_text())
            if (manifest['status']!='complete' or
                file_hash(cell/'external_predictions.csv.gz')!=manifest['prediction_sha256'] or
                manifest['fit_id']!=internal['fit_id']):
                raise ValueError('外部概率来源或冻结拟合身份不完整')
            external_count+=1
            source=manifest.get('source','missing')
            external_sources[source]=external_sources.get(source,0)+1
        except Exception as exc:
            failures.append({'cell':str(cell),'error':'external: '+repr(exc)})
    for group,names in required.items():
        for name in names:
            path=output_root/group/name
            if not path.is_file():
                failures.append({'file':f'{group}/{name}','error':'missing'})
            elif path.stat().st_size==0:
                failures.append({'file':f'{group}/{name}','error':'empty'})
    historical = json.loads((output_root/'analysis_protocol.json').read_text())
    current_protocol = json.loads((ROOT/'configs/analysis_protocol.json').read_text())
    legacy_gains = {
        'observation_gain': 'AUROC(full_model)-AUROC(clinical_state_treatment)',
        'treatment_gain': 'AUROC(clinical_state_treatment)-AUROC(clinical_state)',
        'combined_gain': 'AUROC(full_model)-AUROC(clinical_state)',
        'brier_improvement': 'Brier(clinical_state_treatment)-Brier(full_model)',
    }
    current_gains = {
        'opg': 'AUROC(full_model)-AUROC(clinical_state_treatment)',
        'tpg': 'AUROC(clinical_state_treatment)-AUROC(clinical_state)',
        'cpg': 'AUROC(full_model)-AUROC(clinical_state)',
        'brier_difference': 'Brier(full_model)-Brier(clinical_state_treatment)',
    }
    # The published protocol is immutable; only its metric labels and Brier sign
    # differ from the current source configuration.
    same_other_fields = ({k: v for k, v in historical.items() if k != 'gains'} ==
                         {k: v for k, v in current_protocol.items() if k != 'gains'})
    equivalent = (historical == current_protocol or
                  (same_other_fields and historical.get('gains') == legacy_gains and
                   current_protocol.get('gains') == current_gains))
    if not equivalent:
        failures.append({'file':'analysis_protocol.json','error':'staging protocol differs from repository protocol'})
    contract_path=output_root/'feature_contract.csv'
    if contract_path.is_file():
        contract=pd.read_csv(contract_path)
        formal=set().union(*PREDICTOR_SETS.values())
        missing=formal-set(contract.field)
        if contract.field.duplicated().any() or missing:
            failures.append({'file':'feature_contract.csv','error':f'field contract duplicate or missing formal inputs: {sorted(missing)}'})
    else:
        failures.append({'file':'feature_contract.csv','error':'missing'})
    for required_name in ('field_dictionary_identity.json','repair_data_impact.csv','unknown_reason_summary.csv','source_error_audit.csv',
                          'fig_history_audit.json','raw_rebuild_manifest.json'):
        location=(data_root if required_name=='raw_rebuild_manifest.json' else output_root)/required_name
        if not location.is_file() or location.stat().st_size==0:
            failures.append({'file':required_name,'error':'missing or empty'})
    table_keys={
        'exp1/model_metrics.csv.gz':(['task','model','window_h','seed','predictor_set'],2500),
        'exp1/gain_metrics.csv.gz':(['task','model','window_h','seed'],625),
        'exp1/config_summary.csv.gz':(['task','model','window_h','state_representation'],125),
        'exp2/matched_task_balance.csv.gz':(['task','window_h','seed'],125),
        'exp2/matched_metrics.csv.gz':(['task','model','window_h','seed','predictor_set'],2500),
        'exp2/matched_contrasts.csv.gz':(['task','model','window_h','seed'],625),
        'exp3/gain_components.csv.gz':(['task','model','window_h','seed'],625),
        'exp3/transfer_components.csv.gz':(['task','model','window_h','seed','hospital_id'],None),
        'exp3/transfer_summary.csv.gz':(['task'],5),
        'exp5/hospital_metrics.csv.gz':(['task','model','window_h','seed','hospital_id'],None),
        'exp5/calibration_maps.csv.gz':(['model','seed','predictor_set'],20),
    }
    for relative,(keys,expected_n) in table_keys.items():
        path=output_root/relative
        if not path.is_file():continue
        table=pd.read_csv(path)
        if not set(keys).issubset(table.columns) or table.duplicated(keys).any():
            failures.append({'file':relative,'error':'summary primary key missing or duplicated'})
        if expected_n is not None and len(table)!=expected_n:
            failures.append({'file':relative,'error':f'expected {expected_n} rows, found {len(table)}'})
        if 'analysis_id' in table and not table.analysis_id.eq(protocol['analysis_id']).all():
            failures.append({'file':relative,'error':'mixed analysis identity'})
        if {'n','n_positive','n_negative'}.issubset(table.columns):
            if not (table.n.eq(table.n_positive+table.n_negative)).all():
                failures.append({'file':relative,'error':'patient/event counts inconsistent'})
    source_manifest=output_root/'data_source_manifest.json'
    if source_manifest.is_file():
        sources=json.loads(source_manifest.read_text())
        for relative,entry in {**sources.get('static_raw_inputs',{}),
                               **sources.get('dictionaries',{})}.items():
            path=ROOT/relative
            if not path.is_file() or file_hash(path)!=entry.get('sha256'):
                failures.append({'file':relative,'error':'原始静态输入或字典 SHA 不符'})
        if len(sources.get('static_raw_inputs',{}))!=7 or len(sources.get('dictionaries',{}))!=2:
            failures.append({'file':'data_source_manifest.json','error':'原始静态输入或字典清单不完整'})
        for name,entry in sources.get('processed',{}).items():
            path=data_root/name
            if not path.is_file() or file_hash(path)!=entry.get('sha256'):
                failures.append({'file':name,'error':'处理数据与来源清单 SHA 不符'})
        from src.data.mimic_cohort import _valid_cache
        for name,entry in sources.get('event_caches',{}).items():
            directory=data_root/name
            manifest_path=directory/'manifest.json'
            identity={k:v for k,v in entry['identity'].items() if k in (
                'version','table','source','source_sha256','dictionary_sha256',
                'selected_ids_sha256','selected_ids_count')}
            if (not manifest_path.is_file() or file_hash(manifest_path)!=entry['manifest_sha256']
                    or not _valid_cache(directory,identity)):
                failures.append({'file':name,'error':'原始事件缓存来源或内容 SHA 不符'})
    else:
        failures.append({'file':'data_source_manifest.json','error':'missing'})
    if (data_root/'split_registry.parquet').is_file():
        registry=pd.read_parquet(data_root/'split_registry.parquet')
        if registry.duplicated(['subject_id','seed']).any() or registry.split.isna().any():
            failures.append({'file':'split_registry.parquet','error':'患者划分重复或缺失'})
    else:
        failures.append({'file':'split_registry.parquet','error':'missing'})
    for path,expected in ((output_root/'exp2/matched_task_balance.csv.gz',125),
                          (output_root/'exp5/calibration_maps.csv.gz',20),
                          (output_root/'exp1/model_metrics.csv.gz',2500),
                          (output_root/'exp1/gain_metrics.csv.gz',625),
                          (output_root/'exp2/state_control_metrics.csv.gz',40),
                          (output_root/'exp2/state_control_contrasts.csv.gz',10)):
        if path.is_file() and len(pd.read_csv(path))!=expected:
            failures.append({'file':str(path),'error':f'行数不等于 {expected}'})
    plan_path=output_root/'retrain_plan.csv.gz'
    if plan_path.is_file():
        table=pd.read_csv(plan_path)
        keys=['task','model','window_h','seed','state_representation','predictor_set']
        if len(table)!=2520 or table.duplicated(keys).any():
            failures.append({'file':'retrain_plan.csv.gz','error':'plan keys incomplete or duplicated'})
        else:
            by_key={tuple(row[key] for key in keys):row for _,row in table.iterrows()}
            for row in registry_rows:
                key=tuple(row[key] for key in keys)
                expected=by_key.get(key)
                if expected is None or expected.expected_fit_id!=row['fit_id']:
                    failures.append({'config':str(key),'error':'planned fit identity differs from completed fit'})
            table['status']='complete' if not failures else 'validation_failed'
            atomic_csv(plan_path,table)
    else:
        failures.append({'file':'retrain_plan.csv.gz','error':'missing'})
    balance_path=output_root/'exp2/matched_task_balance.csv.gz'
    if balance_path.is_file():
        balance=pd.read_csv(balance_path)
        if len(balance)!=125 or balance.duplicated(['task','window_h','seed']).any():
            failures.append({'file':str(balance_path),'error':'final task balance coverage invalid'})
        if (balance.n_final_pairs.lt(0)).any() or (balance.balance_pass & balance.max_abs_smd_final.gt(.1)).any():
            failures.append({'file':str(balance_path),'error':'final task balance status inconsistent'})
    maps_path=output_root/'exp5/calibration_maps.csv.gz'
    if maps_path.is_file():
        maps=pd.read_csv(maps_path)
        if len(maps)!=20 or maps.duplicated(['model','seed','predictor_set']).any() or not maps.status.eq('complete').all():
            failures.append({'file':str(maps_path),'error':'calibration map coverage invalid'})
        else:
            from src.exp5.calibration import map_path
            for row in maps.itertuples():
                path=map_path(output_root,row.model,int(row.seed),row.predictor_set)
                if not path.is_file() or file_hash(path)!=row.mapping_file_sha256:
                    failures.append({'file':str(path),'error':'calibration map SHA mismatch'})
    for dataset in ('mimic_iv','eicu'):
        for window in WINDOWS:
            frame=pd.read_parquet(data_root/f'{dataset}_{window}h.parquet')
            for task in TASKS:
                reason=task+'_unknown_reason'
                if reason not in frame:
                    failures.append({'file':f'{dataset}_{window}h.parquet','error':f'{reason} missing'})
                    continue
                if frame.loc[frame[task].isna(),reason].isna().any() or frame.loc[frame[task].isna(),reason].eq('').any():
                    failures.append({'file':f'{dataset}_{window}h.parquet','error':f'{reason} unknown label unclassified'})
                if frame.loc[frame[task].notna(),reason].notna().any() and frame.loc[frame[task].notna(),reason].ne('').any():
                    failures.append({'file':f'{dataset}_{window}h.parquet','error':f'{reason} known label marked unknown'})
    fig_manifest=output_root/'fig_checksum_before.txt'
    if fig_manifest.is_file():
        for line in fig_manifest.read_text().splitlines():
            sha,relative=line.split('  ',1)
            path=ROOT/relative
            if not path.is_file() or file_hash(path)!=sha:
                failures.append({'file':relative,'error':'fig SHA changed'})
    else:
        failures.append({'file':'fig_checksum_before.txt','error':'missing'})
    atomic_csv(output_root/'model_registry.csv.gz',pd.DataFrame(registry_rows))
    report={'protocol_id':protocol['protocol_id'],'models_complete':count,'models_expected':2520,
            'fit_sources':fit_sources,'external_complete':external_count,'external_expected':2500,
            'external_prediction_sources':external_sources,
            'failures':failures,'status':'complete' if count==2520 and external_count==2500 and not failures else 'failed'}
    (output_root/'validation_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print('validation',report['status'],'models',count,'failures',len(failures),flush=True)
    if failures or count!=2520 or external_count!=2500:raise ValueError('正式结果验证失败')


def promote(data_root: Path, output_root: Path):
    """完整核验后以同盘重命名替换正式产物；异常时回滚已移动的旧版本。"""
    from src.formal.release_guard import check_legacy_write
    check_legacy_write(ROOT/'outputs', '旧发布覆盖', published_only=True)
    report = json.loads((output_root / 'validation_report.json').read_text())
    if report.get('status') != 'complete':
        raise ValueError('仅允许已核验的 staging 结果正式替换')
    backup = output_root / 'promotion_backup'
    if backup.exists():
        raise ValueError(f'存在未处理的替换备份: {backup}')
    moves = []
    for source in sorted(data_root.iterdir()):
        if (source.is_file() and source.suffix in ('.parquet', '.json')) or \
           (source.is_dir() and source.name in ('cache_mimic','cache_eicu')):
            moves.append((source, ROOT / 'data/processed' / source.name))
    for relative in ('analysis_protocol.json', 'age_correction_audit.json', 'stage_data_verification.json', 'data_impact.csv', 'repair_data_impact.csv', 'endpoint_eligibility.csv', 'unknown_reason_summary.csv', 'riskset_audit.csv', 'feature_impact.csv', 'data_source_manifest.json',
                     'validation_report.json', 'legacy_split_conflicts.csv', 'split_impact.csv', 'fig_checksum_before.txt',
                     'model_registry.csv.gz', 'run_log.jsonl', 'models/tabular', 'calibration', 'exp1', 'exp2', 'exp3', 'exp4', 'exp5'):
        source = output_root / relative
        if not source.exists():
            raise FileNotFoundError(source)
        moves.append((source, ROOT / 'outputs' / relative))
    for optional in ('stage_migration_audit.json', 'prescription_poe_linkage_audit.json',
                     'feature_contract.csv','field_dictionary_identity.json','retrain_plan.csv.gz','source_error_audit.csv','fig_history_audit.json',
                     'baseline_exp1_config_summary.csv.gz','baseline_exp2_state_control_summary.csv.gz',
                     'baseline_exp3_transfer_summary.csv.gz','baseline_exp4_age_transfer_summary.csv.gz',
                     'baseline_exp5_hospital_summary.csv.gz','baseline_exp5_probability_summary.csv.gz'):
        source=output_root/optional
        if source.exists():
            moves.append((source,ROOT/'outputs'/optional))
    completed = []
    try:
        for source, destination in moves:
            old = backup / destination.relative_to(ROOT)
            old.parent.mkdir(parents=True, exist_ok=True)
            destination.parent.mkdir(parents=True, exist_ok=True)
            had_old = destination.exists()
            if had_old:
                os.replace(destination, old)
            try:
                os.replace(source, destination)
            except BaseException:
                if had_old:
                    os.replace(old, destination)
                raise
            completed.append((source, destination, old, had_old))
        model_root = ROOT / 'outputs/models/tabular'
        from src.exp1.trainer import atomic_json
        for manifest_path in model_root.rglob('manifest.json'):
            manifest = json.loads(manifest_path.read_text())
            manifest['data_root'] = str(ROOT / 'data/processed')
            manifest['output_root'] = str(ROOT / 'outputs')
            manifest['model_artifact_root'] = str(ROOT / 'outputs')
            atomic_json(manifest_path, manifest)
        release = {'protocol_id': report['protocol_id'], 'status': 'complete',
                   'models_complete': report['models_complete'],
                   'external_complete': report['external_complete'],
                   'source_validation_report': 'outputs/validation_report.json'}
        (ROOT / 'outputs/formal_release_manifest.json').write_text(json.dumps(release, ensure_ascii=False, indent=2) + '\n')
    except BaseException:
        for source, destination, old, had_old in reversed(completed):
            os.replace(destination, source)
            if had_old:
                os.replace(old, destination)
        raise
    shutil.rmtree(backup)
    print('promoted', len(completed), 'formal artifacts', flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=('prepare','plan','train','infer','infer-internal','infer-external','match','calibrate','evaluate','collect','validate','promote','run'),required=True)
    p.add_argument('--config',type=Path,default=ROOT/'configs/default.yaml')
    p.add_argument('--data-root',type=Path,default=ROOT/'data/processed/landmark_v3_staging')
    p.add_argument('--output-root',type=Path,default=ROOT/'outputs/.landmark_v3_staging')
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--evaluate-from',choices=('exp1','matching','matched','hospital','diagnosis','age','state'),default='exp1')
    p.add_argument('--evaluate-to',choices=('exp1','matching','matched','hospital','diagnosis','age','state'),default='state')
    a=p.parse_args()
    data_root=a.data_root.resolve();output_root=a.output_root.resolve()
    from src.formal.release_guard import check_legacy_write
    protocol_path=output_root/'analysis_protocol.json'
    current=json.loads((ROOT/'configs/analysis_protocol.json').read_text())
    protocol=json.loads(protocol_path.read_text()) if protocol_path.exists() else current
    if protocol_path.exists() and (protocol.get('analysis_id')!=current.get('analysis_id') or
                                   protocol.get('specialty_expansion')!=current.get('specialty_expansion')):
        raise RuntimeError('目标冻结协议与当前配置冲突，旧入口在写入前拒绝执行')
    steps=('exp1','matching','matched','hospital','diagnosis','age','state')
    legacy_specialty=(a.stage in ('run','calibrate','validate','promote') or
        a.stage=='evaluate' and (steps.index(a.evaluate_from)<=3<=steps.index(a.evaluate_to) or
                                  steps.index(a.evaluate_from)<=6<=steps.index(a.evaluate_to)))
    if legacy_specialty:
        check_legacy_write(output_root, f'{a.stage} 旧专项', protocol)
    else:
        check_legacy_write(output_root, f'{a.stage} 写入正式目录', protocol, published_only=True)
    if not protocol_path.exists():
        output_root.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/'configs/analysis_protocol.json',protocol_path)
    registry=data_root/'split_registry.parquet'
    code_files=[path for folder in ('src','scripts','configs') for path in (ROOT/folder).rglob('*')
                if path.is_file() and path.suffix in ('.py','.yaml','.json')]
    code_identity=hashlib.sha256(''.join(f'{path.relative_to(ROOT)}:{file_hash(path)}\n'
                                      for path in sorted(code_files)).encode()).hexdigest()
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    log=output_root/'run_log.jsonl'
    def record(stage,status,**details):
        entry={'time_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
               'stage':stage,'status':status,'command':' '.join(sys.argv),
               'config':str(a.config.resolve()),'data_root':str(data_root),
               'output_root':str(output_root),'code_commit':commit,
               'code_sha256':code_identity,**details}
        log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('a') as stream:
            stream.write(json.dumps(entry,ensure_ascii=False,default=str)+'\n')
    for stage in (('prepare','plan','train','infer','match','calibrate','evaluate','collect','validate','promote') if a.stage=='run' else (a.stage,)):
        record(stage,'started')
        try:
            if stage=='prepare':prepare(data_root,output_root)
            elif stage=='plan':plan(a.config,data_root,output_root,protocol_path,registry)
            elif stage in ('train','infer','infer-internal','infer-external'):parallel_stage(stage,a.config,data_root,output_root,protocol_path,registry,a.workers)
            elif stage=='match':
                from src.exp2.matching import run as match
                match(output_root,data_root,pd.read_parquet(registry))
            elif stage=='calibrate':
                from src.exp5.calibration import fit_maps
                print('calibration mappings',fit_maps(data_root,output_root,pd.read_parquet(registry),protocol),flush=True)
            elif stage=='evaluate':evaluate(output_root,data_root,protocol,a.workers,a.evaluate_from,a.evaluate_to)
            elif stage=='collect':collect(output_root,protocol)
            elif stage=='validate':validate(data_root,output_root,protocol)
            elif stage=='promote':promote(data_root,output_root)
        except BaseException as exc:
            record(stage,'failed',error=repr(exc),traceback=traceback.format_exc())
            raise
        else:
            if stage=='promote':
                log=ROOT/'outputs/run_log.jsonl'
            record(stage,'complete')

if __name__=='__main__':main()
