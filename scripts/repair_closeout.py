"""五任务专项发布后的只读验收与续跑依赖检查。"""
from __future__ import annotations
import argparse
import datetime as dt
import gzip
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.exp1.trainer import group_dir
from src.exp5.calibration import EPS,METHOD

HISTORICAL_COMMIT='f00feff3801f1a14e46fcb87fd238392848d5a51'
RELEASE_COMMIT='7b77e89d0689791cbfe94e8076e3601f1b346653'
CONFIG_KEYS=['task','model','window_h','seed','predictor_set']
MODEL_KEYS=CONFIG_KEYS+['state_representation']


def git_file(commit:str,relative:str)->bytes:
    return subprocess.check_output(['git','show',f'{commit}:{relative}'],cwd=ROOT)


def digest(path:Path,cache:dict)->str:
    path=path.resolve()
    if path not in cache:
        h=hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
        cache[path]=h.hexdigest()
    return cache[path]


def _table(root:Path,name:str)->pd.DataFrame:
    return pd.read_csv(root/name)


def _keys(frame:pd.DataFrame,columns:list[str],expected:int,name:str):
    if len(frame)!=expected or frame.duplicated(columns).any() or frame[columns].isna().any().any():
        raise ValueError(f'{name} 数量、完整键或唯一性错误：{len(frame)} / {expected}')


def verify_historical_sources(old_state:pd.DataFrame,state:pd.DataFrame,
                              old_maps:pd.DataFrame,maps:pd.DataFrame)->None:
    if old_state.empty or old_maps.empty:raise ValueError('历史来源清单为空')
    _keys(old_state,['task','model','window_h','seed'],len(old_state),'历史状态来源')
    _keys(old_maps,CONFIG_KEYS,len(old_maps),'历史映射来源')
    overlap=old_state.merge(state,on=['task','model','window_h','seed'],suffixes=('_old','_new'),validate='one_to_one')
    if len(overlap)!=len(old_state):raise ValueError('历史状态配置缺项或错位')
    for name in ('baseline_reference_auroc_change','baseline_full_auroc_change','observation_gain_before','observation_gain_after','observation_gain_change'):
        if not (overlap[name+'_old']==overlap[name+'_new']).all():raise ValueError(f'历史状态指标改变：{name}')
    overlap=old_maps.merge(maps,on=CONFIG_KEYS,suffixes=('_old','_new'),validate='one_to_one')
    if len(overlap)!=len(old_maps) or not (overlap.mapping_file_sha256_old==overlap.mapping_file_sha256_new).all():
        raise ValueError('历史校准映射缺项或 SHA 改变')


def verify_mapping_record(root:Path,row,registry_index:pd.DataFrame,cache:dict)->None:
    key=(row.task,row.model,int(row.window_h),int(row.seed),row.predictor_set)
    rel=Path(row.mapping_path)
    expected=Path('calibration')/row.task/f'{int(row.window_h)}h'/row.model/f'seed{int(row.seed)}'/f'{row.predictor_set}.json'
    if rel!=expected:raise ValueError(f'映射路径未使用完整配置键：{key}')
    path=root/rel
    if digest(path,cache)!=row.mapping_file_sha256:raise ValueError(f'映射 SHA 不符：{key}')
    mapping=json.loads(path.read_text())
    model=registry_index.loc[key+('first_measurements',)]
    for field,value in zip(CONFIG_KEYS,key):
        if mapping.get(field)!=value:raise ValueError(f'映射任务或配置键错位：{key}')
    for field,value in (('state_representation','first_measurements'),('fit_id',model.fit_id),('model_sha256',model.model_sha256),('transformer_sha256',model.transformer_sha256),('calibration_id',row.calibration_id),('source_identity',row.source_identity),('method',METHOD),('probability_clip',EPS)):
        if field in ('state_representation','probability_clip') and field not in mapping and row.source=='verified_prior_mapping':
            continue  # 首轮 20 个冻结映射的原始格式没有这一列。
        if mapping.get(field)!=value:raise ValueError(f'映射来源或方法不符：{key}/{field}')

def inspect_published(root:Path, *, historical_commit:str=HISTORICAL_COMMIT,
                      release_commit:str=RELEASE_COMMIT, check_main_files:bool=True)->dict:
    """仅读取指定发布根；任何异常都视为验收失败。"""
    root=Path(root).resolve();cache={}
    protocol=json.loads((root/'analysis_protocol.json').read_text())
    spec=protocol['specialty_expansion'];release=json.loads((root/'formal_release_manifest.json').read_text())
    validation=json.loads((root/'specialty_validation_report.json').read_text())
    identity=spec['analysis_id']
    if release.get('status')!='complete' or release.get('specialty_analysis_id')!=identity or validation.get('status')!='complete' or validation.get('analysis_id')!=identity:
        raise ValueError('发布清单、专项验收与冻结协议的身份不一致')
    if (release.get('models_complete'),release.get('external_complete'))!=(2750,2500):
        raise ValueError('正式发布规模不符')
    for name in ('analysis_protocol.json','formal_release_manifest.json','specialty_all_artifact_sha256.json','specialty_result_sha256.json'):
        expected=hashlib.sha256(git_file(release_commit,'outputs/'+name)).hexdigest()
        if digest(root/name,cache)!=expected:raise ValueError(f'发布源提交中的 {name} 被替换')
    if (len(spec['task_scope']),len(spec['model_scope']),spec['window_h'],len(spec['seeds']),len(spec['predictor_sets']))!=(5,5,24,5,2):
        raise ValueError('冻结专项范围不符')
    registry=_table(root,'model_registry.csv.gz');_keys(registry,MODEL_KEYS,2750,'模型登记表')
    plan=_table(root,'specialty_plan.csv.gz');_keys(plan,CONFIG_KEYS,250,'原扩展计划')
    maps=_table(root,'exp5/calibration_maps.csv.gz');_keys(maps,CONFIG_KEYS,250,'校准索引')
    if not registry.state_representation.eq('first_measurements').sum()==2500 or not registry.state_representation.eq('first_plus_latest').sum()==250:
        raise ValueError('模型登记表状态表征规模不符')
    if not set(map(tuple,maps[CONFIG_KEYS].itertuples(index=False,name=None)))==set(map(tuple,plan[CONFIG_KEYS].itertuples(index=False,name=None))):
        raise ValueError('映射与原扩展计划的配置集合不符')
    state=_table(root,'exp2/state_control_contrasts.csv.gz');_keys(state,['task','model','window_h','seed'],125,'状态对照')
    counts={'exp2/state_control_metrics.csv.gz':500,'exp2/state_control_summary.csv.gz':25,'exp5/calibration_maps.csv.gz':250}
    for name,n in counts.items():
        if len(_table(root,name))!=n:raise ValueError(f'{name} 行数错误')
    old_state=pd.read_csv(io.BytesIO(gzip.decompress(git_file(historical_commit,'outputs/exp2/state_control_contrasts.csv.gz'))))
    old_maps=pd.read_csv(io.BytesIO(gzip.decompress(git_file(historical_commit,'outputs/exp5/calibration_maps.csv.gz'))))
    verify_historical_sources(old_state,state,old_maps,maps)
    # 发布时生成的所有产物 SHA 清单与原发布提交绑定，逐个核验实际文件。
    artifacts=json.loads((root/'specialty_all_artifact_sha256.json').read_text())
    for relative,expected in artifacts.items():
        if not relative.startswith('outputs/') or '..' in Path(relative).parts:raise ValueError('产物清单路径非法')
        path=root/relative.removeprefix('outputs/')
        if digest(path,cache)!=expected:raise ValueError(f'受保护产物 SHA 改变：{relative}')
    aggregate=json.loads((root/'specialty_result_sha256.json').read_text())
    for relative,expected in aggregate.items():
        if digest(root/relative,cache)!=expected:raise ValueError(f'汇总表 SHA 改变：{relative}')
    registry_index=registry.set_index(MODEL_KEYS,verify_integrity=True)
    enhanced_ok=0;maps_ok=0;main_ok=0;external_ok=0
    for row in registry.itertuples(index=False):
        cell=group_dir(root,row.task,row.model,int(row.window_h),int(row.seed),row.state_representation,row.predictor_set)
        manifest=json.loads((cell/'manifest.json').read_text())
        key=(row.task,row.model,int(row.window_h),int(row.seed),row.predictor_set,row.state_representation)
        if any(manifest.get(col)!=value for col,value in zip(MODEL_KEYS,key)):
            raise ValueError(f'模型配置身份不符：{key}')
        if manifest.get('fit_id')!=row.fit_id or manifest.get('prediction_id')!=row.prediction_id or manifest.get('evaluation_id')!=row.evaluation_id:
            raise ValueError(f'模型登记来源不符：{key}')
        if check_main_files or row.state_representation=='first_plus_latest':
            for filename,field in (('model.joblib','model_sha256'),('transformer.joblib','transformer_sha256'),('internal_predictions.csv.gz','prediction_sha256')):
                if manifest[field]!=getattr(row,field) or digest(cell/filename,cache)!=manifest[field]:
                    raise ValueError(f'模型、预处理器或预测 SHA 改变：{key}/{filename}')
        if row.state_representation=='first_measurements':
            external=json.loads((cell/'external_manifest.json').read_text())
            if external['fit_id']!=row.fit_id or (check_main_files and digest(cell/'external_predictions.csv.gz',cache)!=external['prediction_sha256']):
                raise ValueError(f'主模型外部推理来源改变：{key}')
            external_ok+=1;main_ok+=1
        else:enhanced_ok+=1
    for row in maps.itertuples(index=False):
        verify_mapping_record(root,row,registry_index,cache)
        maps_ok+=1
    cfg=json.loads((ROOT/'configs/analysis_protocol.json').read_text())
    return {'status':'complete','analysis_id':identity,'published_root':str(root),'release_commit':release_commit,
            'historical_commit':historical_commit,'historical_state_verified':len(old_state),'historical_maps_verified':len(old_maps),
            'main_models_verified':main_ok,'external_main_predictions_verified':external_ok,
            'enhanced_models_reusable':enhanced_ok,'calibration_maps_reusable':maps_ok,
            'artifact_sha_entries_verified':len(artifacts),'aggregate_sha_entries_verified':len(aggregate),
            'current_config_matches_frozen':cfg==protocol,'formal_risk_fit_count_this_run':0,
            'formal_calibration_fit_count_this_run':0,'formal_inference_count_this_run':0,'formal_statistics_recompute_count_this_run':0,
            'reviewed_utc':dt.datetime.now(dt.timezone.utc).isoformat()}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',required=True,choices=('validate-published','resume-check'))
    p.add_argument('--published-root',type=Path,default=ROOT/'outputs')
    p.add_argument('--audit-dir',type=Path,required=True)
    p.add_argument('--historical-commit',default=HISTORICAL_COMMIT)
    p.add_argument('--release-commit',default=RELEASE_COMMIT)
    a=p.parse_args()
    root=a.published_root.resolve();audit=a.audit_dir.resolve()
    if audit==root or root in audit.parents:raise ValueError('审计目录必须独立于发布目录')
    result=inspect_published(root,historical_commit=a.historical_commit,release_commit=a.release_commit)
    audit.mkdir(parents=True,exist_ok=True)
    stamp=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    result['stage']=a.stage
    if a.stage=='resume-check':
        result['enhanced_action']='reuse_verified';result['calibration_action']='reuse_verified'
        result['new_risk_fits_needed']=0;result['new_calibration_fits_needed']=0
    destination=audit/f'{a.stage}_{stamp}.json'
    destination.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'status':result['status'],'report':str(destination),
                      'enhanced_reusable':result['enhanced_models_reusable'],
                      'maps_reusable':result['calibration_maps_reusable']},ensure_ascii=False))

if __name__=='__main__':main()
