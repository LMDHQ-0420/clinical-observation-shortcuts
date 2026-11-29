"""Quantify the previous CXR proxy and actual timed imaging/culture source records."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data/raw/mimic_iv/mimic-iv-2.2'


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    icu=pd.read_csv(RAW/'icu/icustays.csv.gz',usecols=['stay_id','intime'])
    icu.intime=pd.to_datetime(icu.intime,errors='coerce',format='mixed')
    cxr=pd.read_csv(RAW/'icu/procedureevents.csv.gz',
        usecols=['stay_id','itemid','starttime','storetime','orderid'])
    cxr=cxr.loc[cxr.itemid.isin((225459,229581))].copy()
    cxr.starttime=pd.to_datetime(cxr.starttime,errors='coerce',format='mixed')
    cxr.storetime=pd.to_datetime(cxr.storetime,errors='coerce',format='mixed')
    cxr=cxr.merge(icu,on='stay_id',validate='many_to_one')
    micro=pd.read_csv(RAW/'hosp/microbiologyevents.csv.gz',
        usecols=['hadm_id','spec_itemid','micro_specimen_id','charttime','storetime'])
    micro=micro.loc[micro.spec_itemid.isin((70012,70011))].copy()
    micro.charttime=pd.to_datetime(micro.charttime,errors='coerce',format='mixed')
    micro.storetime=pd.to_datetime(micro.storetime,errors='coerce',format='mixed')
    rows=[]
    for window in (3,6,12,18,24):
        cohort=pd.read_parquet(ROOT/f'data/processed/mimic_iv_{window}h.parquet',
            columns=['stay_id','hadm_id','has_cxr_24h'])
        stays=cohort[['stay_id','hadm_id']].merge(icu,on='stay_id',validate='one_to_one')
        a=cxr.loc[cxr.stay_id.isin(cohort.stay_id)].copy()
        a=a.loc[a.starttime.ge(a.intime)&
            a.starttime.lt(a.intime+pd.Timedelta(hours=window))&
            a.storetime.lt(a.intime+pd.Timedelta(hours=window))]
        b=micro.loc[micro.hadm_id.isin(cohort.hadm_id)].merge(
            stays[['hadm_id','intime']],on='hadm_id',validate='many_to_one')
        collection=b.charttime.ge(b.intime)&b.charttime.lt(b.intime+pd.Timedelta(hours=window))
        available=collection&b.storetime.lt(b.intime+pd.Timedelta(hours=window))
        rows.append({'window_h':window,'n_risk_set':len(cohort),
            'old_cxr_positive_patients':int(cohort.has_cxr_24h.fillna(0).gt(0).sum()),
            'actual_cxr_procedure_rows_available':len(a),
            'actual_cxr_patients_available':a.stay_id.nunique(),
            'blood_culture_specimen_rows_collected':int(collection.sum()),
            'blood_culture_patients_collected':b.loc[collection,'hadm_id'].nunique(),
            'blood_culture_specimen_rows_available':int(available.sum()),
            'blood_culture_patients_available':b.loc[available,'hadm_id'].nunique(),
            'cxr_ids':'225459,229581 in procedureevents',
            'old_false_cxr_ids':'227680 restraint in chartevents; 221214 CT belongs to procedureevents',
            'blood_specimen_ids':'70012,70011 in microbiologyevents',
            'availability_rule':'start/collection time >=ICU admission and source storetime < cutoff'})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output,index=False)
    print(pd.DataFrame(rows)[['window_h','old_cxr_positive_patients','actual_cxr_patients_available',
                             'blood_culture_patients_collected','blood_culture_patients_available']].to_string(index=False))

if __name__=='__main__':main()
