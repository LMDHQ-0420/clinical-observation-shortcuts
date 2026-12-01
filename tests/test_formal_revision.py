"""新正式协议中的模型身份、固定划分和同步重采样验收。"""
from pathlib import Path
import numpy as np
import pandas as pd
from src.formal.identity import fit_identity, prediction_identity
from src.formal.splits import make_registry, split_frame
from src.formal.statistics import paired_interval, seed_synchronous_probability_interval


def _frame():
    return pd.DataFrame({'subject_id':range(100),'stay_id':range(1000,1100),
                         'label':[0,1]*50,'feature':np.arange(100,dtype=float),
                         'audit':0})


def test_fit_identity_tracks_only_actual_inputs():
    train=_frame()
    validation=train.iloc[:20].copy()
    args=('label',['feature'],'lr',42,{'C':1},'pre-v1','impl-v1')
    original=fit_identity(train,validation,*args,False)
    changed=train.copy();changed['audit']=1
    assert fit_identity(changed,validation,*args,False)==original
    changed.loc[0,'feature']+=1
    assert fit_identity(changed,validation,*args,False)!=original
    changed_val=validation.copy();changed_val.loc[0,'label']=1-changed_val.loc[0,'label']
    assert fit_identity(train,changed_val,*args,False)==original
    assert fit_identity(train,changed_val,*args,True)!=fit_identity(train,validation,*args,True)
    assert prediction_identity(original,train,['feature'])!=prediction_identity(original,changed,['feature'])


def test_split_registry_preserves_old_and_assigns_new(tmp_path:Path):
    old=_frame().iloc[:80]
    new=_frame()
    old.to_parquet(tmp_path/'old.parquet',index=False)
    new.to_parquet(tmp_path/'new.parquet',index=False)
    registry=make_registry(tmp_path/'old.parquet',tmp_path/'new.parquet',tmp_path/'registry.parquet')
    assert len(registry)==500
    assert registry.loc[registry.subject_id.lt(80),'source'].eq('legacy').all()
    assert registry.loc[registry.subject_id.ge(80),'source'].eq('new_hash').all()
    parts=split_frame(new,registry,42)
    assert sum(map(len,parts))==100
    assert not(set(parts[0].subject_id)&set(parts[1].subject_id))


def test_synchronous_patient_and_pair_bootstrap():
    y=np.array([0,1,0,1,0,1,0,1])
    p=np.array([.1,.9,.2,.8,.3,.7,.4,.6])
    same={'clinical_state':p,'clinical_state_treatment':p,'full_model':p}
    patient=paired_interval(y,same,50,'patient')
    pair=paired_interval(y,same,50,'pair',np.repeat(np.arange(4),2))
    assert patient['bootstrap_unit']=='patient'
    assert pair['bootstrap_unit']=='matched_pair'
    for result in (patient,pair):
        assert result['bootstrap_valid']>0
        assert result['opg_ci_low']==0
        assert result['cpg_ci_high']==0
    multi=seed_synchronous_probability_interval(y,np.stack([p,p]),np.stack([p,p]),50,'seed')
    assert multi['opg_ci_low']==0
    assert multi['brier_difference_ci_high']==0


def test_rank_bootstrap_matches_sklearn_reference_with_ties_and_pairs():
    import hashlib
    from src.formal.statistics import assess, crgd_metrics, compute_crgd
    y = np.array([0, 1, 1, 0, 0, 1, 0, 1])
    probabilities = {
        'clinical_state': np.array([.2, .6, .6, .4, .1, .7, .3, .8]),
        'observation': np.array([.3, .7, .6, .3, .2, .8, .4, .7]),
        'clinical_state_treatment': np.array([.2, .7, .7, .4, .2, .6, .4, .8]),
        'full_model': np.array([.1, .8, .7, .3, .2, .8, .3, .9]),
    }
    for pair_id in (None, np.repeat(np.arange(4), 2), np.array([10, 10, 20, 20, 20, 30, 30, 30])):
        identity = 'reference/' + ('patient' if pair_id is None else str(len(np.unique(pair_id))))
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], 'big'))
        ids = np.arange(len(y)) if pair_id is None else np.unique(pair_id)
        index = None if pair_id is None else {key: np.flatnonzero(pair_id == key) for key in ids}
        draws = {name: [] for name in ('opg', 'tpg', 'cpg', 'brier_difference')}
        for _ in range(50):
            sampled = rng.choice(ids, len(ids), replace=True)
            ix = sampled if index is None else np.concatenate([index[key] for key in sampled])
            if len(np.unique(y[ix])) < 2:
                continue
            metrics = {name: assess(y[ix], value[ix]) for name, value in probabilities.items()}
            for name, value in crgd_metrics(metrics).items():
                draws[name].append(value)
        result = paired_interval(y, probabilities, 50, identity, pair_id)
        assert result['bootstrap_valid'] == len(draws['opg'])
        for name, values in draws.items():
            assert np.isclose(result[f'{name}_ci_low'], np.quantile(values, .025), atol=1e-12)
            assert np.isclose(result[f'{name}_ci_high'], np.quantile(values, .975), atol=1e-12)


def test_prediction_csv_uses_explicit_identity_and_numeric_types(tmp_path: Path):
    from src.formal.predictions import read_prediction_csv
    base = {'stay_id': [10, 11], 'hospital_id': ['', ''], 'age': [40, 41],
            'window_h': [12, 12], 'seed': [44, 44], 'y_true': [0, 1],
            'probability': [.2, .8], 'fit_id': ['123abc', '123abc'],
            'prediction_id': ['456def', '456def'], 'evaluation_id': ['789ghi', '789ghi']}
    internal = pd.DataFrame({'dataset': ['mimic_iv'] * 2,
                             'subject_id': [100, 101], **base})
    internal.to_csv(tmp_path / 'internal.csv.gz', index=False)
    loaded = read_prediction_csv(tmp_path / 'internal.csv.gz')
    assert loaded.subject_id.dtype == np.dtype('int64')
    assert loaded.hospital_id.isna().all()
    assert loaded.probability.tolist() == [.2, .8]
    external = pd.DataFrame({'dataset': ['eicu'] * 2,
                             'subject_id': ['001-2', '003-4'],
                             **{**base, 'hospital_id': [17, 18]}})
    external.to_csv(tmp_path / 'external.csv.gz', index=False)
    loaded = read_prediction_csv(tmp_path / 'external.csv.gz')
    assert loaded.subject_id.tolist() == ['001-2', '003-4']
    assert loaded.hospital_id.tolist() == [17, 18]


def test_post_cutoff_entry_never_changes_mimic_inputs():
    from src.data.mimic_cohort import _extract_stay_features, VASOPRESSOR_ITEMIDS
    t=pd.Timestamp('2020-01-01')
    cutoff=t+pd.Timedelta(hours=3)
    stay=pd.Series({'stay_id':1,'hadm_id':2,'subject_id':3,'intime':t,
                    'outtime':t+pd.Timedelta(days=4),'anchor_age':50,'age_at_intime':50,'gender':'M',
                    'admission_location':'EMERGENCY','hospital_expire_flag':0,
                    'deathtime':pd.NaT,'dischtime':t+pd.Timedelta(days=5)})
    ce=pd.DataFrame({'charttime':[cutoff-pd.Timedelta(minutes=20)],
                     'available_time':[cutoff+pd.Timedelta(minutes=10)],
                     'itemid':[220045],'valuenum':[72.]})
    le=pd.DataFrame({'charttime':[cutoff-pd.Timedelta(minutes=30)],
                     'available_time':[cutoff+pd.Timedelta(minutes=5)],
                     'itemid':[50912],'valuenum':[1.2]})
    ie=pd.DataFrame({'starttime':[cutoff-pd.Timedelta(minutes=40)],
                     'storetime':[cutoff+pd.Timedelta(minutes=2)],
                     'itemid':[VASOPRESSOR_ITEMIDS[0]],'amount':[1.]})
    pr=pd.DataFrame({'starttime':[cutoff-pd.Timedelta(minutes=15)],
                     'order_time':[cutoff+pd.Timedelta(minutes=1)],
                     'drug':['vancomycin']})
    row=_extract_stay_features(stay,3,ce,le,pr,ie,pd.DataFrame())
    assert np.isnan(row['hr_first']) and np.isnan(row['creatinine_first'])
    assert row['vitals_count_3h']==0 and row['labs_count_3h']==0
    assert row['vasopressors_24h']==0 and row['antibiotics_24h']==0


def test_rank_auc_and_brier_match_sklearn_reference():
    from sklearn.metrics import roc_auc_score, brier_score_loss
    from src.formal.statistics import assess
    rng = np.random.default_rng(20261128)
    for n in (8, 29, 208, 9719):
        y = rng.integers(0, 2, n)
        y[0], y[1] = 0, 1
        probability = rng.integers(0, 20, n) / 20
        result = assess(y, probability)
        assert np.isclose(result['auroc'], roc_auc_score(y, probability), atol=1e-12)
        assert np.isclose(result['brier'], brier_score_loss(y, probability), atol=1e-12)
    single = assess(np.zeros(8, dtype=int), np.linspace(0, 1, 8))
    assert np.isnan(single['auroc']) and np.isfinite(single['brier'])


def test_metrics_recompute_from_the_same_probabilities():
    from src.formal.statistics import assess, crgd_metrics, compute_crgd
    y=np.array([0,0,1,1])
    p={'clinical_state':np.array([.1,.4,.6,.7]),
       'observation':np.array([.2,.3,.6,.8]),
       'clinical_state_treatment':np.array([.1,.2,.7,.8]),
       'full_model':np.array([.05,.25,.8,.9])}
    metrics={name:assess(y,value) for name,value in p.items()}
    result=crgd_metrics(metrics)
    assert np.isclose(result['cpg'],result['opg']+result['tpg'])
    assert np.isclose(result['brier_difference'],
                      np.mean((p['full_model']-y)**2)-
                      np.mean((p['clinical_state_treatment']-y)**2))
    assert np.isnan(assess(np.zeros(4,dtype=int),p['full_model'])['auroc'])
    assert np.isfinite(assess(np.zeros(4,dtype=int),p['full_model'])['brier'])


def test_eicu_revised_lab_and_late_order_are_unavailable():
    from src.data.eicu_cohort import _extract_stay_features
    stay=pd.Series({'patientunitstayid':1,'uniquepid':'abc','hospitalid':2,
                    'unitdischargeoffset':4000,'hospitaldischargeoffset':5000,
                    'age_num':55,'gender':'Male','unitadmitsource':'Emergency Room',
                    'unitdischargestatus':'Alive','hospitaldischargestatus':'Alive'})
    lab=pd.DataFrame({'labresultoffset':[120], 'labresultrevisedoffset':[200],
                      'labname':['creatinine'],'labresult':[1.5]})
    med=pd.DataFrame({'drugstartoffset':[100], 'drugorderoffset':[220],
                      'drugname':['vancomycin']})
    row=_extract_stay_features(stay,3,lab,pd.DataFrame(),med,{},pd.DataFrame())
    assert np.isnan(row['creatinine_first'])
    assert row['labs_count_3h']==0
    assert row['antibiotics_24h']==0 and row['orders_count_24h']==0


def test_exp3_uses_same_hospital_config_rows_for_decomposition(tmp_path:Path):
    from src.exp3.grouping import collect
    (tmp_path/'exp1').mkdir();(tmp_path/'exp5').mkdir()
    internal=[];external=[]
    for seed in (42,43,44,45,46):
        common={'task':'inhosp_mortality','model':'lr','window_h':24,'seed':seed}
        ids={'fit_id_clinical_state':'a','fit_id_clinical_state_treatment':'b',
             'fit_id_full_model':'c'}
        internal.append({**common,**ids,'analysis_id':'test','n':100,'n_positive':10,
                         'n_negative':90,'opg':.02,'tpg':.03,
                         'cpg':.05,'brier_difference':.01,'evaluation_id':'i'})
        external.append({**common,**ids,'analysis_id':'test','hospital_id':1,'n':100,
                         'n_positive':10,'n_negative':90,'eligible':True,
                         'sensitivity_eligible':False,'evaluable':True,
                         'unevaluable_reason':'','evaluation_id':'e',
                         'opg':-.01,'tpg':.04,
                         'cpg':.03})
    pd.DataFrame(internal).to_csv(tmp_path/'exp1/gain_metrics.csv.gz',index=False)
    pd.DataFrame(external).to_csv(tmp_path/'exp5/hospital_metrics.csv.gz',index=False)
    result=collect(tmp_path,{'analysis_id':'test','primary_hospital_bootstrap':20})
    summary=pd.read_csv(tmp_path/'exp3/transfer_summary.csv.gz')
    assert result==(5,5,1)
    assert np.isclose(summary.transfer_opg_change.iloc[0],-.03)
    assert np.isclose(summary.transfer_cpg_change.iloc[0],
                      summary.transfer_opg_change.iloc[0]+
                      summary.transfer_tpg_change.iloc[0])
    assert summary.bootstrap_unit.iloc[0]=='hospital'


def test_mimic_mixed_precision_storetime_is_not_lost():
    from src.data.mimic_cohort import _parse_time
    times=pd.Series(['2165-03-23 14:48:14.05','2165-03-23 14:49:00'])
    parsed=_parse_time(times)
    assert parsed.notna().all()
    assert parsed.iloc[0].microsecond==50000


def test_age_bootstrap_auc_handles_ties():
    from sklearn.metrics import roc_auc_score
    from src.exp4.age_transfer import _bootstrap_auc
    y=np.array([0,0,1,1])
    p=np.array([.2,.5,.5,.8])
    assert np.isclose(_bootstrap_auc(y,p),roc_auc_score(y,p))


def test_canonical_deterioration_endpoint_name():
    from src.data.feature_groups import LABEL_COLS
    from src.exp1.trainer import TASKS
    assert 'deterioration' in TASKS
    assert 'deterioration' in LABEL_COLS
    assert 'sepsis_deterioration' not in TASKS
    assert 'sepsis_deterioration' not in LABEL_COLS


def test_eicu_missing_vitals_leave_deterioration_unknown():
    from src.data.eicu_cohort import _compute_deterioration
    assert np.isnan(_compute_deterioration(pd.DataFrame(), 180, 4000))


def test_stage_verifier_rejects_wrong_age_and_false_eicu_negative(tmp_path: Path):
    from src.formal.data_audit import verify_stage_data
    raw = tmp_path / 'data/raw/mimic_iv/mimic-iv-2.2'
    (raw / 'icu').mkdir(parents=True)
    (raw / 'hosp').mkdir(parents=True)
    pd.DataFrame({'subject_id':[1], 'stay_id':[10],
                  'intime':['2020-01-01 00:00:00']}).to_csv(
                      raw / 'icu/icustays.csv.gz', index=False)
    pd.DataFrame({'subject_id':[1], 'anchor_age':[50], 'anchor_year':[2020]}).to_csv(
        raw / 'hosp/patients.csv.gz', index=False)
    data = tmp_path / 'stage'; data.mkdir()
    for window in (3, 6, 12, 18, 24):
        pd.DataFrame({'stay_id':[10], 'age':[50.0],
                      'deterioration':[np.nan]}).to_parquet(data/f'mimic_iv_{window}h.parquet')
        pd.DataFrame({'stay_id':[20], 'deterioration':[np.nan]}).to_parquet(
            data/f'eicu_{window}h.parquet')
    assert verify_stage_data(tmp_path,data)['eicu_3h']['n_without_vitals']==1
    bad=pd.read_parquet(data/'eicu_3h.parquet');bad['deterioration']=0.0
    bad.to_parquet(data/'eicu_3h.parquet')
    import pytest
    with pytest.raises(ValueError,match='无生命体征'):
        verify_stage_data(tmp_path,data)
    bad['deterioration']=np.nan;bad.to_parquet(data/'eicu_3h.parquet')
    bad=pd.read_parquet(data/'mimic_iv_3h.parquet');bad['age']=49.0
    bad.to_parquet(data/'mimic_iv_3h.parquet')
    with pytest.raises(ValueError,match='入科年龄'):
        verify_stage_data(tmp_path,data)


def test_split_audit_reads_current_deterioration_column(tmp_path: Path):
    from src.formal.splits import audit_legacy_conflicts
    old=pd.DataFrame({'subject_id':list(range(10)),
                      'deterioration':[0,1]*5})
    old.to_parquet(tmp_path/'mimic_iv_3h.parquet')
    registry=pd.DataFrame([{'subject_id':subject_id,'seed':seed,
                            'split':'train' if subject_id<7 else 'test'}
                           for seed in (42,43,44,45,46) for subject_id in range(10)])
    result=audit_legacy_conflicts(tmp_path,registry,('deterioration',),(3,),tmp_path/'audit.csv')
    assert len(result)==5
    assert result.task.eq('deterioration').all()


def test_crgd_signed_identity_and_missing_auc():
    from src.formal.statistics import compute_crgd
    for state, treatment, full in ((.7, .74, .78), (.8, .76, .69), (.73, .73, .73)):
        result = compute_crgd(state, treatment, full)
        assert abs(result['cpg'] - result['tpg'] - result['opg']) <= 1e-12
        assert result['opg'] == full - treatment
    result = compute_crgd(float('nan'), .7, .68)
    assert np.isnan(result['cpg']) and np.isnan(result['tpg'])
    assert result['opg'] < 0
