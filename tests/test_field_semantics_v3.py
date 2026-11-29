from __future__ import annotations
import pandas as pd
import numpy as np
from pathlib import Path
from src.data.semantic_events import (
    mimic_vital_events,eicu_vital_events,completed_gcs,new_episode_after_cutoff,
    MIMIC_VITALS,MIMIC_LAB_CONCEPTS,
)
from src.data.mimic_cohort import _extract_stay_features,_compute_deterioration,_compute_escalation

T=pd.Timestamp('2020-01-01')


def _stay():
    return pd.Series({'stay_id':1,'hadm_id':2,'subject_id':3,'intime':T,
        'outtime':T+pd.Timedelta(days=4),'age_at_intime':50,'gender':'M',
        'admission_location':'EMERGENCY','hospital_expire_flag':0,
        'deathtime':pd.NaT,'dischtime':T+pd.Timedelta(days=5)})


def _mimic_row(ce=None,le=None,ie=None,pe=None):
    return _extract_stay_features(_stay(),3,
        ce if ce is not None else pd.DataFrame(),
        le if le is not None else pd.DataFrame(),
        pd.DataFrame(),ie if ie is not None else pd.DataFrame(),
        pe if pe is not None else pd.DataFrame())


def test_wrong_restraint_record_is_not_chest_imaging_and_procedure_is():
    ce=pd.DataFrame({'charttime':[T+pd.Timedelta(hours=1)],
        'available_time':[T+pd.Timedelta(hours=1)],'itemid':[227680],
        'valuenum':[np.nan],'value':['Wrist']})
    pe=pd.DataFrame({'starttime':[T+pd.Timedelta(hours=1)],
        'endtime':[T+pd.Timedelta(hours=1,minutes=1)],
        'storetime':[T+pd.Timedelta(hours=2)],'itemid':[225459]})
    assert _mimic_row(ce=ce)['has_cxr_24h']==0
    assert _mimic_row(ce=ce,pe=pe)['cxr_count_24h']==1
    pe.loc[0,'storetime']=T+pd.Timedelta(hours=3)
    assert _mimic_row(ce=ce,pe=pe)['has_cxr_24h']==0


def test_dictionary_ids_exist_and_link_to_correct_table():
    root=Path(__file__).resolve().parents[1]/'data/raw/mimic_iv/mimic-iv-2.2'
    items=pd.read_csv(root/'icu/d_items.csv.gz').set_index('itemid')
    labs=pd.read_csv(root/'hosp/d_labitems.csv.gz').set_index('itemid')
    assert all(items.loc[k,'linksto']=='chartevents' for k in MIMIC_VITALS)
    assert set(MIMIC_LAB_CONCEPTS).issubset(labs.index)
    assert 90109 not in labs.index and 52598 not in labs.index
    assert items.loc[225459,'linksto']=='procedureevents'
    assert items.loc[227680,'label']=='Restraint Location_V2'


def test_six_valid_measurements_count_same_in_wide_and_long():
    ids=[220045,220179,220180,223762,220210,220277]
    vals=[80,120,70,37,18,98]
    ce=pd.DataFrame({'charttime':[T+pd.Timedelta(hours=1)]*6,
        'available_time':[T+pd.Timedelta(hours=1,minutes=10)]*6,
        'itemid':ids,'valuenum':vals})
    # duplicate and arterial alternate at the same measurement time do not add counts.
    ce=pd.concat([ce,ce.iloc[[0]],pd.DataFrame({'charttime':[ce.charttime.iloc[0]],
        'available_time':[ce.available_time.iloc[0]],'itemid':[220050],'valuenum':[121]})],ignore_index=True)
    periodic=pd.DataFrame({'observationoffset':[60], 'heartrate':[80],
        'systemicsystolic':[121], 'systemicdiastolic':[70],
        'temperature':[37], 'respiration':[18], 'sao2':[98]})
    aperiodic=pd.DataFrame({'observationoffset':[60],'noninvasivesystolic':[120],
        'noninvasivediastolic':[70]})
    m=mimic_vital_events(ce)
    m=m.loc[m.available_time.lt(T+pd.Timedelta(hours=3))].drop_duplicates(['concept','measurement_time'])
    e=eicu_vital_events(periodic,aperiodic)
    assert len(m)==len(e)==6
    assert _mimic_row(ce=ce)['vitals_count_3h']==6
    periodic['sao2']=periodic['sao2'].astype(object)
    periodic.loc[0,'sao2']='nonnumeric'
    assert len(eicu_vital_events(periodic,aperiodic))==5
    ce.loc[0,'available_time']=T+pd.Timedelta(hours=3)
    assert _mimic_row(ce=ce)['vitals_count_3h']==6  # earlier duplicate is available


def _gcs(time,total):
    eye,verbal,motor=total
    return pd.DataFrame({'charttime':[time]*3,'available_time':[time]*3,
        'itemid':[220739,223900,223901],
        'valuenum':[eye,verbal,motor], 'value':['4','5','6']})


def test_gcs_transient_fall_detected_and_distant_components_rejected():
    cutoff=T+pd.Timedelta(hours=12)
    ce=pd.concat([_gcs(cutoff-pd.Timedelta(hours=1),(4,5,6)),
        _gcs(cutoff+pd.Timedelta(hours=1),(2,2,5)),
        _gcs(cutoff+pd.Timedelta(hours=2),(4,5,6))],ignore_index=True)
    assert _compute_deterioration(ce,cutoff,T+pd.Timedelta(days=4))==1
    distant=_gcs(cutoff+pd.Timedelta(hours=1),(2,2,5))
    distant.loc[0,'charttime']+=pd.Timedelta(hours=22,minutes=54)
    assert completed_gcs(distant).empty
    incomplete=_gcs(cutoff,(4,5,6)).iloc[:2]
    assert completed_gcs(incomplete).empty
    intubated=_gcs(cutoff,(4,1,6));intubated.loc[1,'value']='No Response-ETT'
    assert completed_gcs(intubated).empty


def test_continuous_pressor_record_not_new_episode_and_new_support_is():
    cutoff=T+pd.Timedelta(hours=12)
    ie=pd.DataFrame({'starttime':[T+pd.Timedelta(hours=1),T+pd.Timedelta(hours=13)],
        'endtime':[T+pd.Timedelta(hours=40),T+pd.Timedelta(hours=20)],
        'itemid':[221906,221906], 'amount':[1.,1.]})
    assert _compute_escalation(ie,pd.DataFrame(),cutoff,T+pd.Timedelta(days=4))==0
    pe=pd.DataFrame({'starttime':[T+pd.Timedelta(hours=14)],
        'endtime':[T+pd.Timedelta(hours=30)],'itemid':[225792]})
    assert _compute_escalation(ie,pe,cutoff,T+pd.Timedelta(days=4))==1
    assert _compute_escalation(ie,pd.DataFrame(),cutoff,T+pd.Timedelta(hours=20))!=0


def test_missing_gcs_and_map_remain_unknown():
    assert np.isnan(_compute_deterioration(pd.DataFrame(),T+pd.Timedelta(hours=12),T+pd.Timedelta(days=4)))


def test_final_task_balance_runs_after_unknown_label_filter(tmp_path,monkeypatch):
    from src.exp2 import task_balance as tb
    from src.exp2.matching import BALANCE,CONT,MASK
    monkeypatch.setattr(tb,'TASKS',('icu_mortality',))
    monkeypatch.setattr(tb,'WINDOWS',(3,))
    monkeypatch.setattr(tb,'SEEDS',(42,))
    output=tmp_path/'out';data=tmp_path/'data'
    (output/'exp2').mkdir(parents=True);data.mkdir()
    side=pd.DataFrame({'stay_id':[1,2,3,4], 'subject_id':[1,2,3,4],
        'window_h':[3]*4,'seed':[42]*4,'high_oii':[True,False,True,False],
        'oii':[.7,.3,.8,.2],'logit_ps':[0.,0.1,0.2,0.3]})
    for col in BALANCE:
        side[col]=50. if col=='age' else 1.
    side.to_csv(output/'exp2/matching_side.csv.gz',index=False)
    base=pd.DataFrame({'window_h':[3,3],'seed':[42,42],'pair_index':[0,1],
        'high_stay_id':[1,3],'low_stay_id':[2,4]})
    base.to_csv(output/'exp2/matched_pairs.csv.gz',index=False)
    proto=pd.DataFrame([{'window_h':3,'seed':42,'threshold_train_median':.5,
        'oii_features':['vitals_count_3h'],'caliper_sd':.3,'age_limit_years':10,
        'train_logit_sd':1.,'train_median':[50.]+[1.]*(len(CONT)-1),
        'train_scale':[1.]*len(CONT),'training_quantile_clip_1_99':{}}])
    proto.to_json(output/'exp2/matching_protocol.json',orient='records')
    pd.DataFrame({'stay_id':[1,2,3,4],
        'icu_mortality':[1.,0.,np.nan,0.]}).to_parquet(data/'mimic_iv_3h.parquet')
    balance=tb.build(output,data)
    assert len(balance)==1
    assert balance.iloc[0].n_base_pairs==2
    assert bool(balance.iloc[0].rematched_after_label_filter)
    cov=pd.read_csv(output/'exp2/matched_task_balance_covariates.csv.gz')
    assert set(cov.stage)=={'before','base_matched','final'}
    assert len(cov.loc[cov.stage.eq('final')])==len(BALANCE)


def test_eicu_ventilation_is_not_inferred_from_drug_name():
    from src.data.eicu_cohort import _extract_stay_features
    stay=pd.Series({'patientunitstayid':1,'uniquepid':'p1','hospitalid':1,
        'age_num':60,'gender':'Male','unitadmitsource':'Emergency Department',
        'unitdischargeoffset':5000,'unitdischargestatus':'Alive',
        'hospitaldischargeoffset':6000,'hospitaldischargestatus':'Alive'})
    medication=pd.DataFrame({'medicationid':[1],'drugorderoffset':[20],
        'drugstartoffset':[30],'drugname':['ventilator service']})
    empty=pd.DataFrame()
    base=_extract_stay_features(stay,3,empty,empty,medication,{},empty)
    assert base['mechanical_ventilation_24h']==0
    treatment=pd.DataFrame({'treatmentoffset':[60],
        'treatmentstring':['pulmonary|ventilation and oxygenation|mechanical ventilation']})
    observed=_extract_stay_features(stay,3,empty,empty,medication,{},empty,
        treatment=treatment)
    assert observed['mechanical_ventilation_24h']==1
    treatment.loc[0,'treatmentstring']='pulmonary|ventilation and oxygenation|non-invasive ventilation'
    noninvasive=_extract_stay_features(stay,3,empty,empty,medication,{},empty,
        treatment=treatment)
    assert noninvasive['mechanical_ventilation_24h']==0


def test_eicu_aperiodic_map_is_used_for_deterioration_proxy():
    from src.data.eicu_cohort import _compute_deterioration
    aperiodic=pd.DataFrame({'observationoffset':[100,200],
        'noninvasivemean':[80,60]})
    assert _compute_deterioration(pd.DataFrame(),180,4000,aperiodic)==1


def test_formal_fit_and_inference_are_separate_and_resumable(tmp_path,monkeypatch):
    from src.exp1.trainer import fit_group,group_dir
    from src.data.feature_groups import features_for
    data=tmp_path/'data';out=tmp_path/'out';data.mkdir();out.mkdir()
    features=features_for('clinical_state')
    frame=pd.DataFrame({'subject_id':range(30),'stay_id':range(100,130),
        'icu_mortality':[i%2 for i in range(30)]})
    for k in features:
        frame[k]=[float(i%7) for i in range(30)]
    frame.to_parquet(data/'mimic_iv_3h.parquet',index=False)
    registry=pd.DataFrame({'subject_id':range(30),'seed':[42]*30,
        'split':['train']*18+['validation']*6+['test']*6})
    config={'training':{'seed':42,'logistic':{'max_iter':100,'C':1.,'solver':'lbfgs'},
                        'random_forest':{},'xgboost':{},'lightgbm':{},'mlp':{}}}
    protocol={'analysis_id':'test-v3','endpoint_version':'test-endpoint-v3'}
    args=(config,data,out,protocol,'icu_mortality','lr',3,42,
          'first_measurements','clinical_state',registry)
    fitted=fit_group(*args,action='train')
    cell=group_dir(out,'icu_mortality','lr',3,42,'first_measurements','clinical_state')
    assert fitted['status']=='fitted'
    assert not (cell/'internal_predictions.csv.gz').exists()
    repeated=fit_group(*args,action='train')
    assert repeated['fit_id']==fitted['fit_id']
    completed=fit_group(*args,action='infer')
    assert completed['status']=='complete'
    assert (cell/'internal_predictions.csv.gz').is_file()
    assert completed['fit_id']==fitted['fit_id']
    from src.exp1 import trainer
    monkeypatch.setattr(trainer,'PRIOR_OUTPUT_ROOT',out)
    migrated_out=tmp_path/'migrated'
    migrated_args=(config,data,migrated_out,protocol,'icu_mortality','lr',3,42,
                   'first_measurements','clinical_state',registry)
    assert fit_group(*migrated_args,action='plan')['fit_action']=='reuse_prior_verified'
    monkeypatch.setattr(trainer,'create_and_fit',lambda *a,**k: (_ for _ in ()).throw(AssertionError('unexpected refit')))
    migrated=fit_group(*migrated_args,action='train')
    assert migrated['fit_source']=='verified_previous_fit'
    assert migrated['model_sha256']==completed['model_sha256']


def test_earlier_cutoff_keeps_measurement_available_from_secondary_channel():
    ce=pd.DataFrame({'charttime':[T+pd.Timedelta(hours=1)]*2,
        'available_time':[T+pd.Timedelta(hours=8),T+pd.Timedelta(hours=2)],
        'itemid':[220179,220050],'valuenum':[120,121]})
    row=_extract_stay_features(_stay(),12,ce,pd.DataFrame(),pd.DataFrame(),
        pd.DataFrame(),pd.DataFrame())
    assert row['vitals_count_3h']==1
    assert row['vitals_count_6h']==1
    assert row['vitals_count_12h']==1
    assert row['sbp_first']==120.0


def test_eicu_resp_care_start_requires_explicit_invasive_airway():
    from src.data.eicu_cohort import _extract_labels
    stay=pd.Series({'unitdischargestatus':'Alive','hospitaldischargestatus':'Alive',
        'unitdischargeoffset':5000,'hospitaldischargeoffset':6000})
    empty=pd.DataFrame()
    resp=pd.DataFrame({'ventstartoffset':[200], 'airwaytype':[None]})
    args=(stay,1,empty,empty,empty,180)
    assert _extract_labels(*args,respiratory=resp)['escalation']==0
    resp.loc[0,'airwaytype']='Oral ETT'
    assert _extract_labels(*args,respiratory=resp)['escalation']==1


def test_invalid_creatinine_does_not_resolve_aki_unknown_reason():
    from src.data.mimic_cohort import _extract_labels
    le=pd.DataFrame({'itemid':[50912,50912],
        'charttime':[T+pd.Timedelta(hours=1),T+pd.Timedelta(hours=4)],
        'available_time':[T+pd.Timedelta(hours=2),T+pd.Timedelta(hours=5)],
        'valuenum':[-1.,-1.]})
    label=_extract_labels(_stay(),2,le,pd.DataFrame(),pd.DataFrame(),
        pd.DataFrame(),3)
    assert np.isnan(label['aki'])
    assert label['aki_unknown_reason']=='missing_baseline_creatinine'


def test_event_cache_requires_matching_content_hash(tmp_path):
    from src.data.mimic_cohort import _write_cache_manifest,_valid_cache
    directory=tmp_path/'chartevents';directory.mkdir()
    shard=directory/'1.parquet'
    pd.DataFrame({'stay_id':[1],'itemid':[220045],'valuenum':[80]}).to_parquet(shard,index=False)
    identity={'version':'raw-event-cache-v3','table':'chartevents',
              'source':'synthetic','source_sha256':'source-id',
              'dictionary_sha256':'dictionary-id','selected_ids_sha256':'set-id',
              'selected_ids_count':1}
    _write_cache_manifest(directory,identity)
    assert _valid_cache(directory,identity)
    pd.DataFrame({'stay_id':[1],'itemid':[220045],'valuenum':[100]}).to_parquet(shard,index=False)
    assert not _valid_cache(directory,identity)


def test_eicu_cache_preserves_mixed_infusion_rate_tokens(tmp_path):
    from src.data.eicu_cohort import _flush_shards
    _flush_shards({1: [
        pd.DataFrame({'patientunitstayid': [1], 'drugrate': ['0.5']}),
        pd.DataFrame({'patientunitstayid': [1], 'drugrate': [0.75]}),
        pd.DataFrame({'patientunitstayid': [1], 'drugrate': ['OFF']}),
    ]}, tmp_path)
    saved = pd.read_parquet(tmp_path / '1.parquet')
    assert saved.drugrate.tolist() == ['0.5', '0.75', 'OFF']
    assert pd.to_numeric(saved.drugrate, errors='coerce').notna().sum() == 2
