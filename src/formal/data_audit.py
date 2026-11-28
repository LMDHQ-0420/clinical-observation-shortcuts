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
                old_task='sepsis_deterioration' if task=='deterioration' else task
                a=old.loc[shared,old_task];b=new.loc[shared,task]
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


def normalize_mimic_age(root:Path,data_root:Path) -> dict:
    """兼容本轮缓存扫描时已启动的提取进程，按入科年份校正年龄并原子覆盖 stage。"""
    raw=root/'data/raw/mimic_iv/mimic-iv-2.2'
    stays=pd.read_csv(raw/'icu/icustays.csv.gz',usecols=['subject_id','stay_id','intime'])
    stays['intime']=pd.to_datetime(stays.intime,errors='coerce',format='mixed')
    stays=stays.sort_values(['subject_id','intime']).drop_duplicates('subject_id')
    patients=pd.read_csv(raw/'hosp/patients.csv.gz',usecols=['subject_id','anchor_age','anchor_year'])
    ages=stays.merge(patients,on='subject_id',validate='many_to_one')
    ages['correct_age']=ages.anchor_age+ages.intime.dt.year-ages.anchor_year
    lookup=ages.set_index('stay_id').correct_age
    impact={}
    for window in WINDOWS:
        path=data_root/f'mimic_iv_{window}h.parquet'
        frame=pd.read_parquet(path)
        corrected=frame.stay_id.map(lookup)
        if corrected.isna().any() or corrected.lt(18).any():
            raise ValueError(f'{window}h 校正后年龄缺失或不符合成人风险集')
        changed=int(frame.age.ne(corrected).sum())
        frame['age']=corrected.to_numpy(dtype=float)
        if changed:
            temp=path.with_suffix('.age.tmp.parquet')
            frame.to_parquet(temp,index=False)
            temp.replace(path)
        impact[str(window)]={'n_changed':changed,'n':len(frame)}
    return impact


def normalize_endpoint_names(data_root:Path) -> None:
    """将已启动的暂存提取进程输出统一为操作性 Deterioration 任务键。"""
    for dataset in ('mimic_iv','eicu'):
        for window in WINDOWS:
            path=data_root/f'{dataset}_{window}h.parquet'
            frame=pd.read_parquet(path)
            if 'sepsis_deterioration' not in frame:
                if 'deterioration' not in frame:
                    raise ValueError(f'{path} 缺少 Deterioration 结局')
                continue
            if 'deterioration' in frame:
                raise ValueError(f'{path} 有两个 Deterioration 结局列')
            frame=frame.rename(columns={'sepsis_deterioration':'deterioration'})
            temp=path.with_suffix('.endpoint.tmp.parquet')
            frame.to_parquet(temp,index=False)
            temp.replace(path)
