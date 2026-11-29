"""Build the field contract and fail on absent or wrong-table MIMIC-IV 2.2 IDs."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import pandas as pd
import yaml
from src.data.feature_groups import CLINICAL_STATE_FEATURES, OBSERVATION_FEATURES, TREATMENT_FEATURES, LATEST_VITAL_FEATURES
from src.data.semantic_events import MIMIC_VITALS, MIMIC_LAB_CONCEPTS, EICU_PERIODIC, EICU_APERIODIC, EICU_LAB_CONCEPTS

ROOT=Path(__file__).resolve().parents[1]
CFG=yaml.safe_load((ROOT/'configs/default.yaml').read_text())
M=ROOT/CFG['data']['mimic_iv_dir']
E=ROOT/CFG['data']['eicu_dir']


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    items=pd.read_csv(M/'icu/d_items.csv.gz').set_index('itemid')
    labs=pd.read_csv(M/'hosp/d_labitems.csv.gz').set_index('itemid')
    expected={
        221214:'procedureevents',227680:'chartevents',225459:'procedureevents',229581:'procedureevents',
        225792:'procedureevents',225794:'procedureevents',
        **{k:'chartevents' for k in MIMIC_VITALS},
        **{k:'chartevents' for k in (220739,223900,223901,220052,220181,225312)},
        **{k:'inputevents' for k in (221906,221289,221749,222315,221662)},
    }
    for itemid,table in expected.items():
        if itemid not in items.index or items.loc[itemid,'linksto']!=table:
            raise ValueError(f'Invalid MIMIC d_items mapping: {itemid}, expected {table}')
    for itemid in MIMIC_LAB_CONCEPTS:
        if itemid not in labs.index:
            raise ValueError(f'Absent MIMIC d_labitems mapping: {itemid}')
    for bad in (52598,90109):
        if bad in labs.index:raise ValueError(f'Previously invalid lab ID unexpectedly present: {bad}')
    rows=[]
    def add(name,role,m_source,m_map,e_source,e_map,unit,unit_rule,duplicate,time_rule,missing,zero,comparability,decision,evidence):
        rows.append(dict(field=name,role=role,mimic_version='MIMIC-IV 2.2',mimic_source=m_source,
            mimic_mapping=m_map,eicu_version='eICU-CRD 2.0',eicu_source=e_source,eicu_mapping=e_map,
            unit=unit,unit_rule=unit_rule,duplicate_rule=duplicate,availability_rule=time_rule,
            missing_meaning=missing,zero_meaning=zero,cross_database_comparability=comparability,
            formal_decision=decision,evidence=evidence))
    vital_names=('hr','sbp','dbp','temp','rr','spo2')
    for name in vital_names:
        ids=[str(k) for k,v in MIMIC_VITALS.items() if v[0]==name]
        ecol=[k for k,v in {**EICU_PERIODIC,**EICU_APERIODIC}.items() if v==name]
        source='vitalPeriodic + vitalAperiodic' if name in ('sbp','dbp') else 'vitalPeriodic'
        add(name+'_first','actual measurement','chartevents',','.join(ids),source,','.join(ecol),
            {'hr':'bpm','sbp':'mmHg','dbp':'mmHg','temp':'degC','rr':'breaths/min','spo2':'%'}[name],
            'valid physiological range; 223761 F converted to C',
            'one concept per measurement time; noninvasive BP preferred at ties',
            'MIMIC max(charttime,storetime)<cutoff; eICU observationoffset<cutoff',
            'no valid available observation','not applicable to value','same concept, channel recorded separately',
            'keep','local 2.2 d_items; raw eICU column header')
        add(name+'_latest','actual measurement','chartevents',','.join(ids),'not used externally','',
            {'hr':'bpm','sbp':'mmHg','dbp':'mmHg','temp':'degC','rr':'breaths/min','spo2':'%'}[name],
            'same valid ranges','latest available concept/time',
            'MIMIC charttime and storetime strictly before cutoff','no valid available observation','not applicable',
            'state-enhancement internal only','keep','local d_items and state-control side table')
    lab_names=('creatinine','lactate','wbc','hgb','sodium','potassium','bilirubin','inr')
    for name in lab_names:
        ids=[str(k) for k,v in MIMIC_LAB_CONCEPTS.items() if v==name]
        enames=[k for k,v in EICU_LAB_CONCEPTS.items() if v==name]
        add(name+'_first','resulted laboratory measurement','labevents',','.join(ids),'lab',','.join(enames),
            {'creatinine':'mg/dL','lactate':'mmol/L','wbc':'10^3/uL','hgb':'g/dL','sodium':'mmol/L',
             'potassium':'mmol/L','bilirubin':'mg/dL','inr':'ratio'}[name],
            'raw MIMIC/eICU: mEq/L/mmol/L, 1:1 for monovalent ions' if name in ('sodium','potassium') else 'MIMIC and eICU raw canonical units agree; INR ratio is unitless',
            'one concept per measurement time',
            'MIMIC max(charttime,storetime)<cutoff; eICU max(resultoffset,revisedoffset)<cutoff',
            'no available numeric result','not applicable to value','nominally matched analyte; site assay variation remains',
            'keep','local 2.2 d_labitems; eICU lab names')
    add('age','demographic','patients + icustays','anchor_age + intime.year - anchor_year','patient','age',
        'years','eICU >89 top coded to 89','one index stay per patient','known at index admission','unknown age excluded',
        'not applicable','both adult age; top coding differs','keep','raw patients, patient')
    add('gender','demographic','patients','gender','patient','gender','binary source code',
        'source categories mapped','one index stay per patient','known at admission','missing mapped to unknown in protocol',
        'not applicable','source category definitions differ','keep','raw patients, patient')
    add('admission_source','admission record','admissions','admission_location','patient','unitadmitsource',
        'category','coarse emergency/transfer/elective/other','one admission category',
        'available at ICU admission','unrecognized mapped other','other category, not absent care',
        'coarse category only','keep','raw admissions, patient')
    for wh in (3,6,12,18,24):
        add(f'vitals_count_{wh}h','measurement count','chartevents','six mapped concepts',
            'vitalPeriodic + vitalAperiodic','six mapped concepts','concept-times',
            'numeric valid physiological values','deduplicate concept+timestamp; retain distinct channels for provenance',
            'MIMIC max(chart,store)<min(window,cutoff); eICU observationoffset<min(window,cutoff)',
            'source not available is unknown','0=covered source has no qualifying measurement',
            'same count unit, sampling frequency may differ','rebuild','local source schema and synthetic wide/long regression')
        add(f'labs_count_{wh}h','resulted laboratory count','labevents','13 common analyte concepts',
            'lab','13 matched analyte names','concept-times','numeric results',
            'deduplicate concept+measurement time','result availability before min(window,cutoff)',
            'source unavailable is unknown','0=covered source has no qualifying result',
            'common analyte set','rebuild','local dictionaries and lab names')
        for lab in ('creatinine','lactate'):
            add(f'{lab}_repeat_{wh}h','repeat lab count','labevents',lab,'lab',lab,'additional concept-times',
                'numeric results','max(0,distinct concept-times-1)','available before min(window,cutoff)',
                'source unavailable is unknown','0=no repeat','same repeat unit','rebuild','local source schema')
    for name,concept,unit in [('abg_count_24h','ABG pH/pO2/pCO2','concept-times'),
                              ('has_abg_24h','ABG pH/pO2/pCO2','binary'),
                              ('has_troponin_24h','Troponin I/T','binary'),
                              ('has_lactate_6h','Lactate','binary'),
                              ('has_creatinine_6h','Creatinine','binary')]:
        add(name,'observation event','labevents',concept,'lab',concept,unit,'valid numeric result',
            'one concept per measurement time','result available before named horizon and cutoff',
            'source unavailable unknown','0=no qualifying result','same analyte-level event','rebuild',
            'd_labitems Troponin I=51002, T=51003; 52598 absent')
    for wh in (6,24):
        add(f'orders_count_{wh}h','medication order record count','prescriptions + poe','poe_id',
            'medication','medicationid','distinct medication orders','POE order linked and valid',
            'deduplicate POE ID or medication ID','start and order entry before horizon and cutoff',
            'unlinked or unknown order time excluded','0=no eligible order in covered source',
            'both count drug orders; prescribing workflows differ','rebuild','raw headers; POE linkage audit')
    for name,m_source,m_map,e_source,e_map,meaning in [
        ('antibiotics_24h','prescriptions + poe','drug keyword','medication','drugname keyword','antibiotic order'),
        ('vasopressors_24h','inputevents','221906,221289,221749,222315,221662','infusionDrug','drugname keyword','documented infusion'),
        ('mechanical_ventilation_24h','procedureevents','225792 only','treatment','mechanical ventilation excluding non-invasive','documented invasive support')]:
        add(name,meaning,m_source,m_map,e_source,e_map,'binary','mapped drug/procedure',
            'any qualifying class event','event/entry time before cutoff; source-specific',
            'uncovered source unknown','0=no qualifying documented event',
            'comparable documented support, source charting differs','rebuild',
            'local d_items and raw eICU treatment/infusion names')
    for name,m_source,m_map,e_source,e_map,decision in [
        ('has_cxr_24h','procedureevents','225459,229581','none','none','exclude from formal shared input; MIMIC audit only'),
        ('cxr_count_24h','procedureevents','225459,229581','none','none','exclude from formal shared input; MIMIC audit only'),
        ('has_blood_culture_24h','microbiologyevents','specimen 70012/70011; collection vs result timing unresolved','none','none','delete from formal input'),
    ]:
        add(name,'source-specific observation',m_source,m_map,e_source,e_map,'binary/count',
            'source records only','deduplicate clinical event','reliable order/collection time required',
            'unsupported in eICU','0 cannot mean negative in unsupported source','not comparable',decision,
            'local d_items/d_labitems; 90109 absent; no eICU Blood Culture lab name')
    for name,source,rule in [
        ('icu_mortality','admissions + icustays / patient','exact MIMIC death time vs eICU discharge status'),
        ('inhosp_mortality','admissions / patient','exact MIMIC death time vs eICU hospital discharge status'),
        ('aki','labevents / lab','last available baseline creatinine and next 48h numeric results'),
        ('deterioration','chartevents / vitalPeriodic','complete simultaneous GCS and MAP proxy vs eICU MAP-only exploratory'),
        ('escalation','inputevents + procedureevents / infusionDrug + respiratoryCare + treatment','new treatment episode vs eICU exploratory recorded event with invasive-airway check'),
    ]:
        add(name,'outcome',source,rule,source,rule,'binary/unknown','positive,negative,unknown',
            'one label per eligible landmark','outcome events after cutoff; unknown retained',
            'unknown is not negative','0=observed negative with adequate follow-up',
            'external primary only for mortality','rebuild where changed','raw event schemas and endpoint protocol')
    for vital in vital_names:
        for suffix,meaning in (('_value','last available measured value for matching'),
                               ('_observed','coverage indicator for matching'),
                               ('_charttime','measurement time audit'),
                               ('_available_time','availability time audit')):
            add(vital+suffix,meaning,'chartevents',','.join(str(k) for k,v in MIMIC_VITALS.items() if v[0]==vital),
                'not used for external matching','', 'value/binary/time',
                'same physiological validation as first/latest state','same concept/time dedup',
                'max(charttime,storetime)<cutoff','no valid available record',
                'indicator zero means no qualifying record','internal test matching only','keep',
                'source cache and latest-state manifest')
    for name in ('oii','high_oii','logit_ps'):
        add(name,'derived matching variable','training split + test inputs','fixed training-only scaler/propensity',
            'not used externally','', 'score/binary','training-only fit','one score per test stay',
            'only cutoff-available predictors','undefined if insufficient training values',
            '0 is a score/arm value','internal matched analysis only','keep',
            'matching_protocol.json and task-specific balance')
    for name in ('infection','cardiovascular','respiratory','renal','other_recorded','not_recorded'):
        add('diagnosis_'+name,'pre-cutoff entered diagnosis stratum','not used','',
            'diagnosis + admissionDx','diagnosisoffset/admitdxenteredoffset','binary',
            'keyword categories from recorded text','multi-label; preserve overlapping categories',
            'entry offset strictly before cutoff','no entry is not absence of disease',
            '0=no matching recorded category','external exploratory stratum only','keep',
            'raw eICU diagnosis/admissionDx headers and timing manifest')
    add('hospital_id','site identifier','not used','', 'patient','hospitalid','site key',
        'source hospital identifier','one site per index stay','known at index admission',
        'unknown site excluded from site-specific inference','not applicable',
        'external clustering only','keep','raw eICU patient hospitalid')
    formal=set(CLINICAL_STATE_FEATURES+OBSERVATION_FEATURES+TREATMENT_FEATURES+LATEST_VITAL_FEATURES)
    documented={r['field'] for r in rows}
    if formal-documented:raise ValueError(f'Undocumented formal fields: {formal-documented}')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(a.output,index=False)
    (a.output.parent/'field_dictionary_identity.json').write_text(json.dumps({
        'mimic_d_items_sha256':sha(M/'icu/d_items.csv.gz'),
        'mimic_d_labitems_sha256':sha(M/'hosp/d_labitems.csv.gz'),
        'mimic_version':'2.2','eicu_version':'2.0','contract_rows':len(rows)},indent=2)+'\n')
    print('field contract',len(rows),'formal fields',len(formal),a.output)

if __name__=='__main__':main()
