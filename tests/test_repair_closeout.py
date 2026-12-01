"""旧入口写前保护和同版本发布只读行为的隔离回归。"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from src.formal.release_guard import check_legacy_write
from src.exp2 import state_control
from src.exp5 import calibration,collect as hospital_collect
from scripts import run_formal,specialty_expand,repair_closeout

ROOT=Path(__file__).resolve().parents[1]


def frozen_root(tmp_path):
    root=tmp_path/'published';root.mkdir()
    protocol=json.loads((ROOT/'configs/analysis_protocol.json').read_text())
    (root/'analysis_protocol.json').write_text(json.dumps(protocol))
    (root/'exp2').mkdir();(root/'exp2/state_control_metrics.csv.gz').write_bytes(b'protected')
    return root,protocol


def signature(root):
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}


@pytest.mark.parametrize('start,end',[('state','state'),('hospital','hospital'),('exp1','state')])
def test_old_evaluate_rejected_before_any_write(tmp_path,start,end):
    root,protocol=frozen_root(tmp_path);before=signature(root)
    with pytest.raises(RuntimeError,match='旧入口'):
        run_formal.evaluate(root,tmp_path,protocol,workers=1,from_step=start,to_step=end)
    assert signature(root)==before
    command=[sys.executable,str(ROOT/'scripts/run_formal.py'),'--stage','evaluate','--output-root',str(root),
             '--data-root',str(tmp_path),'--evaluate-from',start,'--evaluate-to',end]
    result=subprocess.run(command,capture_output=True,text=True)
    assert result.returncode!=0 and '旧入口' in result.stderr
    assert signature(root)==before


def test_wrapper_and_public_modules_cannot_write(tmp_path,monkeypatch):
    root,protocol=frozen_root(tmp_path);before=signature(root)
    with pytest.raises(RuntimeError,match='旧入口'):
        state_control.collect(root,protocol)
    with pytest.raises(RuntimeError,match='旧入口'):
        hospital_collect.collect(root,protocol,workers=1)
    with pytest.raises(RuntimeError,match='旧入口'):
        calibration.fit_maps(tmp_path,root,pd.DataFrame(),protocol)
    with pytest.raises(RuntimeError,match='旧入口'):
        calibration.evaluate_maps(root)
    command=[sys.executable,str(ROOT/'scripts/exp2_ablation_severity.py'),'--output-root',str(root),'--data-root',str(tmp_path)]
    result=subprocess.run(command,capture_output=True,text=True)
    assert result.returncode!=0 and ('旧入口' in result.stderr or '旧入口' in result.stdout)
    assert signature(root)==before


def test_frozen_protocol_conflict_fails_before_write(tmp_path):
    root,protocol=frozen_root(tmp_path);before=signature(root)
    other=json.loads(json.dumps(protocol));other['specialty_expansion']['analysis_id']='different'
    with pytest.raises(RuntimeError,match='冲突'):
        check_legacy_write(root,'旧状态增强统计',other)
    assert signature(root)==before


def test_published_no_op_without_staging_or_logs(tmp_path,monkeypatch):
    root,protocol=frozen_root(tmp_path);stage=tmp_path/'no_staging'
    (root/'formal_release_manifest.json').write_text(json.dumps({'specialty_analysis_id':protocol['specialty_expansion']['analysis_id']}))
    monkeypatch.setattr(specialty_expand,'BASE',root)
    monkeypatch.setattr(specialty_expand,'STAGE',stage)
    monkeypatch.setattr(repair_closeout,'inspect_published',lambda path:{'analysis_id':protocol['specialty_expansion']['analysis_id']})
    before=signature(root)
    assert specialty_expand.published_no_op() is True
    specialty_expand.promote(1)
    specialty_expand.promote(1)
    assert signature(root)==before and not stage.exists()
    stage.mkdir();(stage/'analysis_protocol.json').write_text(json.dumps({'specialty_expansion':{'analysis_id':'wrong'}}))
    with pytest.raises(ValueError,match='冲突'):
        specialty_expand.published_no_op()


def test_readonly_inspection_never_fits_or_predicts(tmp_path,monkeypatch):
    root,protocol=frozen_root(tmp_path)
    def fail(*args,**kwargs):raise AssertionError('只读验收触发了拟合、推理或重算')
    monkeypatch.setattr(calibration,'_fit_map',fail)
    monkeypatch.setattr(specialty_expand,'_train_one',fail)
    monkeypatch.setattr(specialty_expand,'_infer_one',fail)
    monkeypatch.setattr(specialty_expand,'state_evaluate',fail)
    with pytest.raises(FileNotFoundError):
        repair_closeout.inspect_published(root)
    assert not (root/'model_registry.csv.gz').exists()


def test_historical_source_set_rejects_metric_and_map_tampering():
    import gzip,io
    root=ROOT/'outputs'
    prior_state=pd.read_csv(io.BytesIO(gzip.decompress(repair_closeout.git_file(repair_closeout.HISTORICAL_COMMIT,'outputs/exp2/state_control_contrasts.csv.gz'))))
    prior_maps=pd.read_csv(io.BytesIO(gzip.decompress(repair_closeout.git_file(repair_closeout.HISTORICAL_COMMIT,'outputs/exp5/calibration_maps.csv.gz'))))
    state=pd.read_csv(root/'exp2/state_control_contrasts.csv.gz')
    maps=pd.read_csv(root/'exp5/calibration_maps.csv.gz')
    repair_closeout.verify_historical_sources(prior_state,state,prior_maps,maps)
    altered=state.copy();altered.loc[0,'observation_gain_change']+=0.01
    # 必须篡改历史配置，避免依赖 CSV 行顺序。
    key=prior_state.iloc[0][['task','model','window_h','seed']].to_dict()
    ix=state.index[(state.task==key['task'])&(state.model==key['model'])&(state.window_h==key['window_h'])&(state.seed==key['seed'])][0]
    altered=state.copy();altered.loc[ix,'observation_gain_change']+=0.01
    with pytest.raises(ValueError,match='历史状态指标改变'):
        repair_closeout.verify_historical_sources(prior_state,altered,prior_maps,maps)
    changed=maps.copy()
    key=prior_maps.iloc[0]
    ix=maps.index[(maps.task==key.task)&(maps.model==key.model)&(maps.window_h==key.window_h)&(maps.seed==key.seed)&(maps.predictor_set==key.predictor_set)][0]
    changed.loc[ix,'mapping_file_sha256']='0'*64
    with pytest.raises(ValueError,match='历史校准映射'):
        repair_closeout.verify_historical_sources(prior_state,state,prior_maps,changed)


def test_mapping_full_key_and_sha_faults(tmp_path):
    import shutil
    source=pd.read_csv(ROOT/'outputs/exp5/calibration_maps.csv.gz')
    row=next(r for r in source.itertuples(index=False) if r.source=='new_source_validation_fit')
    target=tmp_path/row.mapping_path;target.parent.mkdir(parents=True)
    shutil.copyfile(ROOT/'outputs'/row.mapping_path,target)
    model=pd.read_csv(ROOT/'outputs/model_registry.csv.gz').set_index(repair_closeout.MODEL_KEYS,verify_integrity=True)
    repair_closeout.verify_mapping_record(tmp_path,row,model,{})
    with pytest.raises(ValueError,match='映射 SHA'):
        repair_closeout.verify_mapping_record(tmp_path,row._replace(mapping_file_sha256='0'*64),model,{})
    payload=json.loads(target.read_text());payload['task']='wrong_task';target.write_text(json.dumps(payload))
    new_sha=hashlib.sha256(target.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match='映射任务或配置键错位'):
        repair_closeout.verify_mapping_record(tmp_path,row._replace(mapping_file_sha256=new_sha),model,{})
    target.unlink()
    with pytest.raises(FileNotFoundError):
        repair_closeout.verify_mapping_record(tmp_path,row,model,{})


def test_published_protocol_tamper_fails_against_release_commit(tmp_path):
    root=tmp_path/'outputs';root.mkdir()
    for name in ('analysis_protocol.json','formal_release_manifest.json','specialty_validation_report.json'):
        (root/name).write_bytes((ROOT/'outputs'/name).read_bytes())
    protocol=json.loads((root/'analysis_protocol.json').read_text())
    protocol['specialty_expansion']['analysis_id']='tampered'
    (root/'analysis_protocol.json').write_text(json.dumps(protocol))
    with pytest.raises(ValueError,match='身份不一致'):
        repair_closeout.inspect_published(root)


def test_failed_promotion_rolls_back_first_move_and_metadata(tmp_path,monkeypatch):
    root=tmp_path/'outputs';stage=tmp_path/'staging';root.mkdir();stage.mkdir()
    monkeypatch.setattr(specialty_expand,'BASE',root)
    monkeypatch.setattr(specialty_expand,'STAGE',stage)
    monkeypatch.setattr(specialty_expand,'published_no_op',lambda:False)
    for name in ('validation_report.json','formal_release_manifest.json'):
        (root/name).write_text('old-'+name)
    (stage/'specialty_validation_report.json').write_text(json.dumps({'status':'complete','analysis_id':'test'}))
    plan=pd.DataFrame([{'task':'icu_mortality','model':'lr','window_h':24,'seed':42,
                        'predictor_set':'full_model','enhanced_action':'retrain'}])
    plan.to_csv(stage/'specialty_plan.csv.gz',index=False)
    source=specialty_expand.enhanced_cell(stage,'icu_mortality','lr',24,42,'full_model')
    dest=specialty_expand.enhanced_cell(root,'icu_mortality','lr',24,42,'full_model')
    source.mkdir(parents=True);dest.mkdir(parents=True)
    (source/'marker').write_text('new');(dest/'marker').write_text('old')
    before={name:(root/name).read_bytes() for name in ('validation_report.json','formal_release_manifest.json')}
    with pytest.raises(FileNotFoundError):
        specialty_expand.promote(1)
    assert (source/'marker').read_text()=='new'
    assert (dest/'marker').read_text()=='old'
    assert all((root/name).read_bytes()==content for name,content in before.items())


@pytest.mark.parametrize('stage',['calibrate','validate','promote'])
def test_legacy_specialty_cli_stages_rejected_without_directory_creation(tmp_path,stage):
    root=tmp_path/'unused_outputs'
    command=[sys.executable,str(ROOT/'scripts/run_formal.py'),'--stage',stage,
             '--output-root',str(root),'--data-root',str(tmp_path)]
    result=subprocess.run(command,capture_output=True,text=True)
    assert result.returncode!=0 and '旧入口' in result.stderr
    assert not root.exists()


def test_direct_old_validation_rejected_before_registry_write(tmp_path):
    root,protocol=frozen_root(tmp_path);before=signature(root)
    with pytest.raises(RuntimeError,match='旧入口'):
        run_formal.validate(tmp_path,root,protocol)
    assert signature(root)==before


def test_snapshot_compare_detects_content_and_file_set_changes(tmp_path):
    from scripts.repair_snapshot import compare
    before=tmp_path/'before.jsonl';after=tmp_path/'after.jsonl'
    before.write_text(json.dumps({'path':'outputs/a','bytes':1,'sha256':'a'})+'\n')
    after.write_text(json.dumps({'path':'outputs/a','bytes':1,'sha256':'b'})+'\n'+json.dumps({'path':'fig/new.pdf','bytes':1,'sha256':'c'})+'\n')
    result=compare(before,after)
    assert result['status']=='changed'
    assert result['changed']==['outputs/a'] and result['added']==['fig/new.pdf']


def test_freeze_plan_reuses_task_window_mapping_path(tmp_path):
    root=tmp_path/'outputs';root.mkdir()
    baseline={'fit_id':'fit','model_sha256':'model_sha','transformer_sha256':'preprocess_sha'}
    path=specialty_expand.mapping_path(root,'icu_mortality','lr',24,42,'full_model')
    path.parent.mkdir(parents=True)
    mapping={'task':'icu_mortality','model':'lr','window_h':24,'seed':42,'predictor_set':'full_model',
             'fit_id':'fit','model_sha256':'model_sha','transformer_sha256':'preprocess_sha',
             'source_identity':'source','method':specialty_expand.METHOD}
    path.write_text(json.dumps(mapping))
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    index=pd.DataFrame([{'task':'icu_mortality','model':'lr','window_h':24,'seed':42,'predictor_set':'full_model',
                         'mapping_path':str(path.relative_to(root)),'mapping_file_sha256':sha,'source_identity':'source',
                         'state_representation':'first_measurements'}])
    assert specialty_expand.reusable_mapping(index,root,'icu_mortality','lr',24,42,'full_model',baseline)
    assert not specialty_expand.reusable_mapping(index,root,'aki','lr',24,42,'full_model',baseline)
    assert not specialty_expand.reusable_mapping(index,root,'icu_mortality','lr',24,43,'full_model',baseline)
    index.loc[0,'mapping_file_sha256']='0'*64
    assert not specialty_expand.reusable_mapping(index,root,'icu_mortality','lr',24,42,'full_model',baseline)


def test_cli_rejects_frozen_vs_current_protocol_conflict_before_log(tmp_path):
    root,protocol=frozen_root(tmp_path)
    protocol['specialty_expansion']['analysis_id']='other_release'
    (root/'analysis_protocol.json').write_text(json.dumps(protocol))
    before=signature(root)
    command=[sys.executable,str(ROOT/'scripts/run_formal.py'),'--stage','prepare',
             '--output-root',str(root),'--data-root',str(tmp_path)]
    result=subprocess.run(command,capture_output=True,text=True)
    assert result.returncode!=0 and '冻结协议与当前配置冲突' in result.stderr
    assert signature(root)==before
