"""按原始索引住院和截点重算风险集排除原因。"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

WINDOWS=(3,6,12,18,24)


def riskset_audit(root: Path, data_root: Path, destination: Path) -> pd.DataFrame:
    rows=[]
    mimic=root/'data/raw/mimic_iv/mimic-iv-2.2'
    icu=pd.read_csv(mimic/'icu/icustays.csv.gz',usecols=['subject_id','hadm_id','stay_id','intime','outtime'])
    icu[['intime','outtime']]=icu[['intime','outtime']].apply(pd.to_datetime,errors='coerce')
    icu=icu.sort_values(['subject_id','intime']).drop_duplicates('subject_id')
    patients=pd.read_csv(mimic/'hosp/patients.csv.gz',usecols=['subject_id','anchor_age','anchor_year','dod'])
    patients['dod']=pd.to_datetime(patients.dod,errors='coerce')
    admission=pd.read_csv(mimic/'hosp/admissions.csv.gz',usecols=['hadm_id','deathtime'])
    admission['deathtime']=pd.to_datetime(admission.deathtime,errors='coerce')
    frame=icu.merge(patients,on='subject_id').merge(admission,on='hadm_id')
    frame=frame.loc[(frame.anchor_age+frame.intime.dt.year-frame.anchor_year).ge(18)].copy()
    for window in WINDOWS:
        cutoff=frame.intime+pd.Timedelta(hours=window)
        no_out=frame.outtime.isna()
        exited=~no_out & frame.outtime.le(cutoff)
        predeath=~(no_out|exited) & frame.deathtime.notna() & frame.deathtime.le(cutoff)
        date_ambiguous=~(no_out|exited|predeath) & frame.deathtime.isna() & frame.dod.notna() & frame.dod.dt.normalize().le(cutoff.dt.normalize())
        included=~(no_out|exited|predeath|date_ambiguous)
        actual=pd.read_parquet(data_root/f'mimic_iv_{window}h.parquet',columns=['stay_id'])
        if int(included.sum())!=len(actual) or set(frame.loc[included,'stay_id'])!=set(actual.stay_id):
            raise ValueError(f'MIMIC {window}h 风险集与处理数据不一致')
        rows.append({'dataset':'mimic_iv','window_h':window,'n_index_adult':len(frame),
                     'n_missing_discharge':int(no_out.sum()),'n_exited_by_cutoff':int(exited.sum()),
                     'n_death_by_cutoff':int(predeath.sum()),
                     'n_date_only_death_ambiguous':int(date_ambiguous.sum()),
                     'n_included':int(included.sum())})
    eicu=root/'data/raw/eicu/eicu-collaborative-research-database-2.0'
    patient=pd.read_csv(eicu/'patient.csv.gz',usecols=['uniquepid','patientunitstayid','unitvisitnumber','age','unitdischargeoffset'])
    patient=patient.sort_values(['uniquepid','unitvisitnumber','patientunitstayid']).drop_duplicates('uniquepid')
    age=pd.to_numeric(patient.age.astype(str).str.replace('> ','').str.replace('>',''),errors='coerce')
    adult=patient.loc[age.ge(18)].copy()
    for window in WINDOWS:
        no_out=adult.unitdischargeoffset.isna()
        exited=~no_out & adult.unitdischargeoffset.le(window*60)
        included=~(no_out|exited)
        actual=pd.read_parquet(data_root/f'eicu_{window}h.parquet',columns=['stay_id'])
        if int(included.sum())!=len(actual) or set(adult.loc[included,'patientunitstayid'])!=set(actual.stay_id):
            raise ValueError(f'eICU {window}h 风险集与处理数据不一致')
        rows.append({'dataset':'eicu','window_h':window,'n_index_adult':len(adult),
                     'n_missing_discharge':int(no_out.sum()),'n_exited_by_cutoff':int(exited.sum()),
                     'n_death_by_cutoff':0,'n_date_only_death_ambiguous':0,
                     'n_included':int(included.sum())})
    result=pd.DataFrame(rows)
    destination.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(destination,index=False)
    return result


def feature_impact(root:Path,data_root:Path,destination:Path) -> pd.DataFrame:
    """按四组实际模型输入比较新旧值；NaN 与 NaN 视为相同。"""
    from src.data.feature_groups import PREDICTOR_SETS, LABEL_COLS
    rows=[]
    for dataset in ('mimic_iv','eicu'):
        for window in WINDOWS:
            old=pd.read_parquet(root/f'data/processed/{dataset}_{window}h.parquet').set_index('stay_id')
            new=pd.read_parquet(data_root/f'{dataset}_{window}h.parquet').set_index('stay_id')
            if old.index.has_duplicates or new.index.has_duplicates:
                raise ValueError(f'{dataset}/{window}h stay_id 重复')
            shared=old.index.intersection(new.index)
            for predictor_set,features in PREDICTOR_SETS.items():
                a=old.loc[shared,features];b=new.loc[shared,features]
                equal=a.eq(b) | (a.isna() & b.isna())
                changed=int((~equal.all(axis=1)).sum())
                rows.append({'dataset':dataset,'window_h':window,
                             'quantity':'predictor_set','name':predictor_set,
                             'n_old':len(old),'n_new':len(new),'n_shared':len(shared),
                             'n_new_only':len(new)-len(shared),'n_removed':len(old)-len(shared),
                             'n_changed_on_shared':changed})
            for task in LABEL_COLS:
                a=old.loc[shared,task];b=new.loc[shared,task]
                changed=int((~(a.eq(b)|(a.isna()&b.isna()))).sum())
                rows.append({'dataset':dataset,'window_h':window,
                             'quantity':'endpoint','name':task,
                             'n_old':len(old),'n_new':len(new),'n_shared':len(shared),
                             'n_new_only':len(new)-len(shared),'n_removed':len(old)-len(shared),
                             'n_changed_on_shared':changed})
    result=pd.DataFrame(rows)
    destination.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(destination,index=False)
    return result



def verify_stage_data(root: Path, data_root: Path) -> dict:
    """确认正式暂存队列已使用规范结局键、入科年龄与未知标签。"""
    raw=root/'data/raw/mimic_iv/mimic-iv-2.2'
    stays=pd.read_csv(raw/'icu/icustays.csv.gz',usecols=['subject_id','stay_id','intime'])
    stays['intime']=pd.to_datetime(stays.intime,errors='coerce',format='mixed')
    stays=stays.sort_values(['subject_id','intime']).drop_duplicates('subject_id')
    patients=pd.read_csv(raw/'hosp/patients.csv.gz',usecols=['subject_id','anchor_age','anchor_year'])
    ages=stays.merge(patients,on='subject_id',validate='many_to_one')
    ages['correct_age']=ages.anchor_age+ages.intime.dt.year-ages.anchor_year
    lookup=ages.set_index('stay_id').correct_age
    with_vitals=set()
    for folder in ('cache_eicu/vitalPeriodic','cache_eicu/vitalAperiodic'):
        with_vitals.update(int(path.stem) for path in (data_root/folder).glob('*.parquet'))
    report={}
    for dataset in ('mimic_iv','eicu'):
        for window in WINDOWS:
            path=data_root/f'{dataset}_{window}h.parquet'
            frame=pd.read_parquet(path)
            if 'deterioration' not in frame or 'sepsis_deterioration' in frame:
                raise ValueError(f'{path} 未采用规范 Deterioration 结局键')
            key=f'{dataset}_{window}h'
            if dataset=='mimic_iv':
                expected=frame.stay_id.map(lookup)
                if expected.isna().any() or not frame.age.eq(expected).all():
                    raise ValueError(f'{path} 入科年龄未正确计算')
                report[key]={'n':len(frame),'age_verified':True}
            else:
                missing=~frame.stay_id.isin(with_vitals)
                if frame.loc[missing,'deterioration'].notna().any():
                    raise ValueError(f'{path} 无生命体征记录者被判为非恶化')
                report[key]={'n':len(frame),'n_without_vitals':int(missing.sum()),
                             'unknown_verified':True}
    return report


def repair_data_impact(root:Path,data_root:Path,destination:Path)->pd.DataFrame:
    """Field- and endpoint-level coverage/change audit on corresponding index stays."""
    from src.data.feature_groups import PREDICTOR_SETS,LABEL_COLS,LATEST_VITAL_FEATURES
    formal=set(LATEST_VITAL_FEATURES)
    for cols in PREDICTOR_SETS.values():formal.update(cols)
    excluded={'has_cxr_24h','cxr_count_24h','has_blood_culture_24h','blood_culture_sent_24h'}
    rows=[]
    for dataset in ('mimic_iv','eicu'):
        for window in WINDOWS:
            old=pd.read_parquet(root/f'data/processed/{dataset}_{window}h.parquet').set_index('stay_id')
            new=pd.read_parquet(data_root/f'{dataset}_{window}h.parquet').set_index('stay_id')
            shared=old.index.intersection(new.index)
            for field in sorted(formal|excluded):
                if field.endswith('_latest'):continue
                a=old[field] if field in old else pd.Series(np.nan,index=old.index)
                b=new[field] if field in new else pd.Series(np.nan,index=new.index)
                aa=a.loc[shared];bb=b.loc[shared]
                changed=int((~(aa.eq(bb)|(aa.isna()&bb.isna()))).sum())
                rows.append({'dataset':dataset,'window_h':window,'type':'feature','name':field,
                    'formal_use':field in formal,'decision':'excluded' if field in excluded else 'retained_or_rebuilt',
                    'n_old':len(old),'n_new':len(new),'n_shared':len(shared),
                    'n_old_observed':int(a.notna().sum()),'n_new_observed':int(b.notna().sum()),
                    'n_old_nonzero':int(pd.to_numeric(a,errors='coerce').fillna(0).ne(0).sum()),
                    'n_new_nonzero':int(pd.to_numeric(b,errors='coerce').fillna(0).ne(0).sum()),
                    'n_changed_shared':changed,'n_old_positive':np.nan,'n_new_positive':np.nan,
                    'n_old_unknown':np.nan,'n_new_unknown':np.nan})
            for task in LABEL_COLS:
                aa=old[task].loc[shared];bb=new[task].loc[shared]
                changed=int((~(aa.eq(bb)|(aa.isna()&bb.isna()))).sum())
                a=old[task];b=new[task]
                rows.append({'dataset':dataset,'window_h':window,'type':'endpoint','name':task,
                    'formal_use':True,'decision':'rebuild' if task in ('deterioration','escalation','aki') else 'verify',
                    'n_old':len(old),'n_new':len(new),'n_shared':len(shared),
                    'n_old_observed':int(a.notna().sum()),'n_new_observed':int(b.notna().sum()),
                    'n_old_nonzero':np.nan,'n_new_nonzero':np.nan,'n_changed_shared':changed,
                    'n_old_positive':int(a.sum()),'n_new_positive':int(b.sum()),
                    'n_old_unknown':int(a.isna().sum()),'n_new_unknown':int(b.isna().sum())})
    # The matching and 24h state-enhancement features live in a separate
    # pre-cutoff side table rather than the landmark cohort parquet.
    old_side=pd.read_parquet(root/'data/processed/mimic_iv_clinical_state.parquet')
    new_side=pd.read_parquet(data_root/'mimic_iv_clinical_state.parquet')
    for window in WINDOWS:
        left=old_side.loc[old_side.window_h.eq(window)].set_index('stay_id')
        right=new_side.loc[new_side.window_h.eq(window)].set_index('stay_id')
        shared=left.index.intersection(right.index)
        for vital in ('hr','sbp','dbp','temp','rr','spo2'):
            names=[(vital+'_value',vital+'_value','matching'),
                   (vital+'_observed',vital+'_observed','matching')]
            if window==24:
                names.append((vital+'_latest',vital+'_value','state_enhancement'))
            for name,source,role in names:
                a=left[source];b=right[source]
                aa=a.loc[shared];bb=b.loc[shared]
                changed=int((~(aa.eq(bb)|(aa.isna()&bb.isna()))).sum())
                rows.append({'dataset':'mimic_iv','window_h':window,'type':role,
                    'name':name,'formal_use':True,'decision':'rebuild',
                    'n_old':len(left),'n_new':len(right),'n_shared':len(shared),
                    'n_old_observed':int(a.notna().sum()),'n_new_observed':int(b.notna().sum()),
                    'n_old_nonzero':int(pd.to_numeric(a,errors='coerce').fillna(0).ne(0).sum()),
                    'n_new_nonzero':int(pd.to_numeric(b,errors='coerce').fillna(0).ne(0).sum()),
                    'n_changed_shared':changed,'n_old_positive':np.nan,
                    'n_new_positive':np.nan,'n_old_unknown':np.nan,'n_new_unknown':np.nan})
    out=pd.DataFrame(rows)
    destination.parent.mkdir(parents=True,exist_ok=True)
    out.to_csv(destination,index=False)
    return out
