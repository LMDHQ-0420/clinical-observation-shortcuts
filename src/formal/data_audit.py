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
    patients=pd.read_csv(mimic/'hosp/patients.csv.gz',usecols=['subject_id','anchor_age','dod'])
    patients['dod']=pd.to_datetime(patients.dod,errors='coerce')
    admission=pd.read_csv(mimic/'hosp/admissions.csv.gz',usecols=['hadm_id','deathtime'])
    admission['deathtime']=pd.to_datetime(admission.deathtime,errors='coerce')
    frame=icu.merge(patients,on='subject_id').merge(admission,on='hadm_id')
    frame=frame.loc[frame.anchor_age.ge(18)].copy()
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
