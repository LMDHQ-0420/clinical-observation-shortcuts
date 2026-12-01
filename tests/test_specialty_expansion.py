"""五任务专项的范围、来源隔离与患者配对回归检查。"""
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
import pytest
from scripts import specialty_expand as expansion
from src.exp1.trainer import prepare_frame
from src.data.feature_groups import features_for


def test_specialty_scope_and_paths_are_unique():
    _,spec=expansion.load_protocol()
    cells=list(expansion.state_cells(spec))
    assert len(cells)==250
    assert len(set(cells))==250
    assert all(window==24 for _,_,window,_,_ in cells)
    assert set(spec['task_scope'])=={'icu_mortality','inhosp_mortality','aki','deterioration','escalation'}
    assert set(spec['model_scope'])=={'lr','rf','xgb','lgbm','mlp'}
    paths=[expansion.mapping_path(Path('/tmp/example'),*cell) for cell in cells]
    assert len(set(paths))==250
    assert all(len([f for f in ('hr_latest','sbp_latest','dbp_latest','temp_latest','rr_latest','spo2_latest') if f in features_for(ps,'first_plus_latest')])==6 for ps in spec['predictor_sets'])


def test_latest_missing_does_not_drop_known_patient(monkeypatch):
    cohort=pd.DataFrame({'stay_id':[1,2,3],'window_h':[24]*3,'aki':[1.0,0.0,np.nan]})
    side=pd.DataFrame({'stay_id':[1,2,3],'window_h':[24]*3,
                       **{f'{v}_value':[1.0,np.nan,4.0] for v in ('hr','sbp','dbp','temp','rr','spo2')}})
    def fake_read(path,*args,**kwargs):
        return side.copy() if str(path).endswith('mimic_iv_clinical_state.parquet') else cohort.copy()
    monkeypatch.setattr(pd,'read_parquet',fake_read)
    result=prepare_frame(Path('/tmp/example'),'aki',24,'first_plus_latest')
    assert result.stay_id.tolist()==[1,2]
    assert np.isnan(result.loc[result.stay_id.eq(2),'hr_latest'].iloc[0])
    assert result.aki.tolist()==[1.0,0.0]


def test_four_predictions_must_share_patient_order_and_labels(monkeypatch):
    _,spec=expansion.load_protocol()
    spec=dict(spec,state_patient_bootstrap=0)
    monkeypatch.setattr(expansion,'load_protocol',lambda:({},spec))
    base=pd.DataFrame({'subject_id':[1,2,3,4],'stay_id':[11,22,33,44],
                       'y_true':[0,1,0,1],'probability':[.1,.8,.2,.9]})
    wrong=base.iloc[[1,0,2,3]].reset_index(drop=True)
    def fake_read(root,task,model,window,seed,state,ps):
        frame=wrong if state=='first_measurements' and ps=='full_model' else base
        return {'fit_id':'f','evaluation_id':'e','prediction_id':'p','cohort_id':'c','split_id':'s','fit_source':'test'},frame
    monkeypatch.setattr(expansion,'read_group',fake_read)
    with pytest.raises(ValueError,match='严格配对'):
        expansion._state_one(('aki','rf',24,42))


def test_four_probability_bootstrap_uses_one_patient_draw(monkeypatch):
    _,spec=expansion.load_protocol()
    spec=dict(spec,state_patient_bootstrap=50)
    monkeypatch.setattr(expansion,'load_protocol',lambda:({},spec))
    y=np.array([0,1,0,1,0,1,0,1])
    probabilities={'clinical_state_treatment':np.array([.15,.75,.25,.65,.30,.55,.20,.70]),
                   'full_model':np.array([.10,.85,.35,.80,.25,.60,.30,.90])}
    def fake_read(root,task,model,window,seed,state,ps):
        frame=pd.DataFrame({'subject_id':np.arange(8),'stay_id':np.arange(8)+100,
                            'y_true':y,'probability':probabilities[ps]})
        return {'fit_id':state+ps,'evaluation_id':'e','prediction_id':'p','cohort_id':'c','split_id':'s','fit_source':'test'},frame
    monkeypatch.setattr(expansion,'read_group',fake_read)
    _,contrast=expansion._state_one(('icu_mortality','rf',24,42))
    assert contrast['bootstrap_valid']==50
    assert contrast['observation_gain_change']==pytest.approx(0,abs=1e-15)
    assert contrast['observation_gain_change_ci_low']==pytest.approx(0,abs=1e-15)
    assert contrast['observation_gain_change_ci_high']==pytest.approx(0,abs=1e-15)
    assert contrast['baseline_reference_auroc_change_ci_low']==pytest.approx(0,abs=1e-15)


def test_probability_summary_weights_hospitals_not_patient_counts(tmp_path,monkeypatch):
    spec={'analysis_id':'toy','task_scope':['aki'],'model_scope':['rf'],'seeds':[42,43,44,45,46],
          'hospital_bootstrap':40}
    monkeypatch.setattr(expansion,'load_protocol',lambda:({},spec))
    monkeypatch.setattr(expansion,'STAGE',tmp_path)
    rows=[]
    for hospital,n,brier_gain in [('A',100,.10),('B',1000,-.10)]:
        for seed in spec['seeds']:
            for variant in ('raw','source_calibrated'):
                for predictor_set in ('clinical_state_treatment','full_model'):
                    rows.append({'analysis_id':'toy','dataset':'eicu','scope':'hospital','task':'aki','model':'rf',
                                 'window_h':24,'seed':seed,'hospital_id':hospital,'variant':variant,
                                 'predictor_set':predictor_set,'auroc':.7,'brier':.20 if predictor_set=='clinical_state_treatment' else .20-brier_gain,
                                 'fit_id':predictor_set,'evaluation_id':'same','evaluable':True,'unevaluable_reason':'',
                                 'n':n,'n_positive':n//10,'n_negative':n-n//10,
                                 'eligible_hospital':True,'sensitivity_eligible':True})
    interval=pd.DataFrame([{'analysis_id':'toy','task':'aki','model':'rf','window_h':24,'hospital_id':hospital,
                            'variant':variant,'bootstrap_unit':'patient','bootstrap_seed':1,'bootstrap_requested':40,
                            'bootstrap_valid':40,'bootstrap_invalid_single_class':0,
                            'observation_gain_ci_low':0,'observation_gain_ci_high':0,
                            'brier_improvement_ci_low':0,'brier_improvement_ci_high':0}
                           for hospital in ('A','B') for variant in ('raw','source_calibrated')])
    expansion.atomic_csv(tmp_path/'exp5/interval_shards/aki_rf.csv.gz',interval)
    expansion.probability_evaluate(1,pd.DataFrame(rows))
    result=pd.read_csv(tmp_path/'exp5/probability_summary.csv.gz')
    overall=result.loc[result.scope.eq('hospital_equal_overall')]
    assert len(overall)==2
    assert overall.n_hospitals.eq(2).all()
    assert np.allclose(overall.brier_improvement,0,atol=1e-15)
    assert overall.bootstrap_seed.nunique()==1
