#!/usr/bin/env python3
"""Read frozen landmark-v3 outputs and prepare paired, auditable figure tables."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs'; DATA=OUT/'figure_data'; STATS=OUT/'figure_statistics'
TASKS=['icu_mortality','inhosp_mortality','aki','deterioration','escalation']
MODELS=['lr','rf','xgb','lgbm','mlp']; SEEDS=[42,43,44,45,46]
PRIMARY=TASKS[:2]
SOURCES={}; RECORDS={}
def read(exp,name):
 p=OUT/exp/name; d=pd.read_csv(p); SOURCES[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest(); return d
def save(name,d,stats=False,source=None,unit=None):
 folder=STATS if stats else DATA; folder.mkdir(parents=True,exist_ok=True); p=folder/(name+'.csv.gz'); d.to_csv(p,index=False,compression={'method':'gzip','mtime':0}); RECORDS[name]={'file':str(p.relative_to(ROOT)),'rows':len(d),'columns':list(d.columns),'source':source or [],'unit':unit};return d
def unique(d,keys,name):
 if d.duplicated(keys).any():raise ValueError(f'{name}: duplicate key {keys}')
def finite(d,col):return d[pd.to_numeric(d[col],errors='coerce').notna()].copy()
def pair(d,keys,cols,a='clinical_state_treatment',b='full_model'):
 unique(d,keys+['predictor_set'],'pair inputs'); left=d[d.predictor_set==a][keys+cols].rename(columns={c:c+'_reference' for c in cols}); right=d[d.predictor_set==b][keys+cols].rename(columns={c:c+'_full' for c in cols}); p=left.merge(right,on=keys,validate='one_to_one');
 if len(p)!=len(left) or len(p)!=len(right):raise ValueError('pair key loss')
 return p

def bootstrap_hosp(d,col,n=5000,seed=20261130):
 vals=d[col].to_numpy(float); rng=np.random.default_rng(seed); draws=rng.choice(vals,size=(n,len(vals)),replace=True).mean(axis=1); return {'mean':float(vals.mean()),'ci_low':float(np.quantile(draws,.025)),'ci_high':float(np.quantile(draws,.975)),'n_hospitals':len(vals),'bootstrap_valid':n}

def main():
 DATA.mkdir(parents=True,exist_ok=True);STATS.mkdir(parents=True,exist_ok=True)
 ex1m=read('exp1','model_metrics.csv.gz'); ex1g=read('exp1','gain_metrics.csv.gz'); cfg=read('exp1','config_summary.csv.gz')
 unique(ex1m,['task','model','window_h','seed','state_representation','predictor_set'],'exp1 models')
 save('fig1b',ex1m[['task','model','window_h','seed','state_representation','predictor_set','auroc','evaluable']],source=['exp1/model_metrics.csv.gz'],unit='algorithm-window-seed configuration')
 save('fig1c',ex1g[['task','model','window_h','seed','state_representation','observation_gain','evaluable']],source=['exp1/gain_metrics.csv.gz'],unit='algorithm-window-seed configuration')
 bal=read('exp2','matched_task_balance.csv.gz'); bc=read('exp2','matched_task_balance_covariates.csv.gz')
 unique(bal,['task','window_h','seed'],'matching groups'); unique(bc,['task','window_h','seed','stage','covariate'],'balance covariates')
 if (bal.balance_pass.sum(),len(bal))!=(107,125):raise ValueError('matched balance identity')
 save('fig2a',bc[bc.stage.isin(['before','final'])].assign(abs_smd=lambda x:x.smd.abs()).groupby(['covariate','stage'],dropna=False).agg(median_abs_smd=('abs_smd','median'),min_abs_smd=('abs_smd','min'),max_abs_smd=('abs_smd','max'),n_valid=('abs_smd','count'),n_groups=('smd','size'),n_unassessable=('smd',lambda x:x.isna().sum())).reset_index(),source=['exp2/matched_task_balance.csv.gz','exp2/matched_task_balance_covariates.csv.gz'],unit='task-window-seed matching group')
 save('fig2a_groups',bal,stats=True,source=['exp2/matched_task_balance.csv.gz'],unit='matching group')
 mc=read('exp2','matched_contrasts.csv.gz'); unique(mc,['task','model','window_h','seed'],'matched contrast'); good=mc[(mc.balance_pass==True)&mc.observation_gain.notna()].copy()
 if len(good)!=535:raise ValueError('expected 535 eligible contrasts')
 save('fig2b',good[['task','model','window_h','seed','combined_gain','observation_gain','n_pairs']],source=['exp2/matched_contrasts.csv.gz'],unit='eligible algorithm-window-seed configuration')
 keys=['task','model','window_h','seed']; fitcols=['fit_id_clinical_state','fit_id_observation','fit_id_clinical_state_treatment','fit_id_full_model']; orig=ex1g[keys+['state_representation','observation_gain']+fitcols].rename(columns={'observation_gain':'original_gain'});match=good[keys+['observation_gain']+fitcols].rename(columns={'observation_gain':'matched_gain'}); common=orig.merge(match,on=keys,validate='one_to_one',suffixes=('_original','_matched'));
 for fit in fitcols:
  if not (common[fit+'_original']==common[fit+'_matched']).all():raise ValueError(f'Fig2C fit identity mismatch: {fit}')
 if len(common)!=535:raise ValueError('matched original intersection')
 save('fig2c',common,source=['exp1/gain_metrics.csv.gz','exp2/matched_contrasts.csv.gz'],unit='common eligible configuration')
 sc=read('exp2','state_control_contrasts.csv.gz'); sm=read('exp2','state_control_metrics.csv.gz'); ss=read('exp2','state_control_summary.csv.gz'); unique(sc,keys,'state control'); save('fig2d',sc,source=['exp2/state_control_contrasts.csv.gz','exp2/state_control_metrics.csv.gz'],unit='paired seed');save('fig2d_formal_summary',ss,stats=True,source=['exp2/state_control_summary.csv.gz'],unit='five-seed formal mean')
 context=read('exp2','context_metrics.csv.gz'); save('ext_context',context,source=['exp2/context_metrics.csv.gz'],unit='context-by-configuration')
 gc=read('exp3','gain_components.csv.gz'); unique(gc,keys,'components'); err=np.nanmax(abs(gc.combined_gain-gc.treatment_gain-gc.observation_gain));
 if err>1e-10:raise ValueError(f'gain addition {err}')
 save('fig3a',gc[keys+['combined_gain','observation_gain']],source=['exp3/gain_components.csv.gz'],unit='algorithm-window-seed configuration'); save('fig3b',gc[keys+['treatment_gain']],source=['exp3/gain_components.csv.gz'],unit='algorithm-window-seed configuration')
 tr=read('exp3','transfer_components.csv.gz'); trs=read('exp3','transfer_summary.csv.gz'); unique(tr,keys+['hospital_id'],'transfer'); t=tr[(tr.eligible==True)&(tr.evaluable==True)&tr.observation_external_minus_internal.notna()].copy(); cnt=t.groupby(['task','hospital_id','window_h','model']).seed.nunique().rename('n_seeds').reset_index();t=t.merge(cnt,on=['task','hospital_id','window_h','model'],validate='many_to_one');t=t[t.n_seeds==5]; modelh=t.groupby(['task','hospital_id','window_h','model'],as_index=False).agg(gain_change=('observation_external_minus_internal','mean'),n_seeds=('seed','nunique')); nmod=modelh.groupby(['task','hospital_id','window_h']).model.nunique().rename('n_models').reset_index();modelh=modelh.merge(nmod,on=['task','hospital_id','window_h'],validate='many_to_one');modelh=modelh[modelh.n_models==5]; save('fig3c_model_hospital',modelh,stats=True,source=['exp3/transfer_components.csv.gz'],unit='hospital-model-window five-seed mean');h=modelh.groupby(['task','hospital_id','window_h'],as_index=False).agg(gain_change=('gain_change','mean'),n_models=('model','nunique'));save('fig3c',h[h.task.isin(PRIMARY)],source=['exp3/transfer_components.csv.gz','exp3/transfer_summary.csv.gz'],unit='hospital-window five-model mean');save('ext_transfer',h[~h.task.isin(PRIMARY)],source=['exp3/transfer_components.csv.gz'],unit='hospital-window five-model mean');save('fig3c_formal_summary',trs,stats=True,source=['exp3/transfer_summary.csv.gz'],unit='formal hospital-weighted task summary')
 am=read('exp4','age_metrics.csv.gz'); ae=read('exp4','age_eligibility.csv');ac=read('exp4','age_contrasts.csv.gz');at=read('exp4','age_transfer_contrasts.csv.gz');ats=read('exp4','age_transfer_summary.csv.gz');
 a=am[am.environment.isin(['internal','external_pooled']) & (am.eligible==True)&(am.evaluable==True)].copy();ak=keys+['age_group'];have=a.groupby(ak).environment.nunique().rename('n_env').reset_index();a=a.merge(have,on=ak,validate='many_to_one');a=a[a.n_env==2];save('fig4a',a[a.task.isin(PRIMARY)][['task','model','window_h','seed','environment','age_group','observation_gain','n']],source=['exp4/age_metrics.csv.gz','exp4/age_eligibility.csv'],unit='common eligible configuration by age')
 ag=ac[ac.environment.isin(['internal','external_pooled'])].copy(); ak=keys;both=ag.groupby(ak).environment.nunique().rename('n_env').reset_index();ag=ag.merge(both,on=ak,validate='many_to_one');ag=ag[(ag.n_env==2)&ag.age_gap_observation_gain.notna()];save('fig4b',ag[ag.task.isin(PRIMARY)],source=['exp4/age_contrasts.csv.gz'],unit='paired age-gap configuration')
 atp=at[(at.environment=='external_pooled')&at.age_gap_transfer_change.notna()].copy();save('fig4c',atp[atp.task.isin(PRIMARY)],source=['exp4/age_transfer_contrasts.csv.gz','exp4/age_transfer_summary.csv.gz'],unit='algorithm-window-seed change');save('ext_age',at[(at.environment=='external_hospital')&(~at.task.isin(PRIMARY))],source=['exp4/age_transfer_contrasts.csv.gz'],unit='hospital algorithm-window-seed change');save('fig4c_formal_summary',ats,stats=True,source=['exp4/age_transfer_summary.csv.gz'],unit='five-seed summary')
 cm=read('exp5','calibration_metrics.csv.gz'); cb=read('exp5','calibration_bins.csv.gz'); eligibility=read('exp5','hospital_eligibility.csv'); maps=read('exp5','calibration_maps.csv.gz');
 unique(maps,['task','model','window_h','seed','predictor_set'],'calibration maps'); mk=['task','model','window_h','seed','predictor_set','fit_id','calibration_id']; check=cm[mk].drop_duplicates().merge(maps[mk],on=mk,how='left',indicator=True,validate='one_to_one');
 if not (check._merge=='both').all():raise ValueError('calibration fit/map identity mismatch')
 cm=cm[(cm.task=='inhosp_mortality')&(cm.window_h==24)&cm.model.isin(['lr','lgbm'])].copy();ck=['dataset','scope','task','model','window_h','seed','hospital_id','variant'];unique(cm,ck+['predictor_set'],'calibration metrics');
 p=pair(cm,ck,['n','n_positive','n_negative','auroc','brier','evaluable','fit_id','calibration_id']);
 for c in ['n','n_positive','n_negative']:
  if not (p[c+'_reference']==p[c+'_full']).all():raise ValueError(f'calibration evaluation mismatch {c}')
 p['observation_gain']=p.auroc_full-p.auroc_reference;p['brier_error_increase']=p.brier_full-p.brier_reference
 save('calibration_contrasts',p,stats=True,source=['exp5/calibration_metrics.csv.gz'],unit='paired domain/hospital seed probability version')
 external=p[(p.dataset=='eicu')&(p.scope=='hospital')&(p.variant=='source_calibrated')].copy();external=external.merge(eligibility[['task','window_h','hospital_id','eligible','sensitivity_eligible']],on=['task','window_h','hospital_id'],validate='many_to_one');external=external[(external.evaluable_reference==True)&(external.evaluable_full==True)];
 hs=external.groupby(['model','hospital_id']).agg(n_seeds=('seed','nunique'),brier_error_increase=('brier_error_increase','mean'),observation_gain=('observation_gain','mean'),eligible=('eligible','first'),sensitivity_eligible=('sensitivity_eligible','first')).reset_index();hs=hs[hs.n_seeds==5]; mainh=hs[hs.eligible==True];sens=hs[hs.sensitivity_eligible==True];
 if any(mainh.groupby('model').size()!=148) or any(sens.groupby('model').size()!=58):raise ValueError('calibration hospital eligibility 148/58')
 save('fig5b',mainh,source=['exp5/calibration_metrics.csv.gz','exp5/hospital_eligibility.csv'],unit='hospital five-seed mean');save('fig5d',mainh,source=['exp5/calibration_metrics.csv.gz','exp5/hospital_eligibility.csv'],unit='hospital five-seed paired differences');save('ext_calibration_sensitivity_hospitals',sens,source=['exp5/calibration_metrics.csv.gz','exp5/hospital_eligibility.csv'],unit='hospital five-seed mean')
 rows=[]
 for label,grp in [('main_148',mainh),('sensitivity_58',sens)]:
  for model,g in grp.groupby('model'):
   row={'scope':label,'model':model,'variant':'source_calibrated','bootstrap_seed':20261130,'bootstrap_requested':5000,'bootstrap_unit':'hospital','direction':'full_model minus clinical_state_treatment'}; row.update(bootstrap_hosp(g,'brier_error_increase'));rows.append(row)
 bs=pd.DataFrame(rows);save('calibration_contrast_summary',bs,stats=True,source=['exp5/calibration_metrics.csv.gz','exp5/hospital_eligibility.csv'],unit='equal-hospital paired bootstrap')
 internal=p[(p.dataset=='mimic_iv')&(p.scope=='pooled')&(p.variant=='source_calibrated')].copy();internal=internal[['model','seed','observation_gain','brier_error_increase']];internal['environment']='internal'; extpoints=bs[bs.scope=='main_148'][['model','mean','ci_low','ci_high','n_hospitals']].rename(columns={'mean':'brier_error_increase'});extpoints['environment']='external';save('fig5a_internal',internal,source=['exp5/calibration_metrics.csv.gz'],unit='source test seed');save('fig5a_external',extpoints,source=['exp5/calibration_metrics.csv.gz','exp5/hospital_eligibility.csv'],unit='equal-hospital mean and bootstrap CI')
 eligible_ids=set(mainh.hospital_id.unique());bins=cb[(cb.dataset=='eicu')&(cb.scope=='hospital')&(cb.variant=='source_calibrated')&cb.hospital_id.isin(eligible_ids)&(cb.task=='inhosp_mortality')&(cb.window_h==24)].copy();
 m=cm[(cm.dataset=='eicu')&(cm.scope=='hospital')&(cm.variant=='source_calibrated')&cm.hospital_id.isin(eligible_ids)][['model','seed','hospital_id','predictor_set','n']].rename(columns={'n':'N_h'});unique(m,['model','seed','hospital_id','predictor_set'],'N_h'); bins=bins.merge(m,on=['model','seed','hospital_id','predictor_set'],validate='many_to_one'); sums=bins.groupby(['model','seed','hospital_id','predictor_set']).n.sum().reset_index().merge(m,on=['model','seed','hospital_id','predictor_set'],validate='one_to_one');
 if not (sums.n==sums.N_h).all():raise ValueError('calibration bins N_h mismatch')
 bins['w']=bins.n/bins.N_h;bins['weighted_pred']=bins.w*bins.predicted_mean;bins['weighted_obs']=bins.n_positive/bins.N_h
 curves=bins.groupby(['model','seed','predictor_set','bin_index'],as_index=False).agg(weighted_pred=('weighted_pred','sum'),weighted_obs=('weighted_obs','sum'),weight=('w','sum'),n_hospitals=('n',lambda x:int((x>0).sum())),n_patients=('n','sum'));curves['predicted_risk']=curves.weighted_pred/curves.weight.replace(0,np.nan);curves['observed_risk']=curves.weighted_obs/curves.weight.replace(0,np.nan);save('fig5c',curves,source=['exp5/calibration_bins.csv.gz','exp5/calibration_metrics.csv.gz','exp5/hospital_eligibility.csv'],unit='equal-hospital seed-bin curve');center=curves.groupby(['model','predictor_set','bin_index'],as_index=False).agg(predicted_risk=('predicted_risk','mean'),observed_risk=('observed_risk','mean'),n_seeds=('observed_risk','count'),n_hospitals_min=('n_hospitals','min'));save('calibration_curve_summary',center,stats=True,source=['exp5/calibration_bins.csv.gz','exp5/calibration_metrics.csv.gz'],unit='descriptive five-seed center')
 save('ext_reversal',read('exp5','hospital_reversal.csv.gz'),source=['exp5/hospital_reversal.csv.gz'],unit='hospital configuration reversal fraction')
 # Plotting primitives: explicitly record every displayed distribution's center, spread, and sample count.
 specs={'fig1b':[(['task','predictor_set'],'auroc')],'fig1c':[(['task','model'],'observation_gain'),(['task','model','window_h'],'observation_gain')],'fig2b':[(['task','window_h'],'combined_gain'),(['task','window_h'],'observation_gain')],'fig2c':[(['task','window_h'],'original_gain'),(['task','window_h'],'matched_gain')],'fig2d':[(['model'],'observation_gain_before'),(['model'],'observation_gain_after')],'fig3a':[(['task'],'combined_gain'),(['task'],'observation_gain')],'fig3b':[(['task'],'treatment_gain')],'fig3c':[(['task','window_h'],'gain_change')],'fig3c_model_hospital':[(['task','window_h','model'],'gain_change')],'fig4a':[(['task','age_group','environment'],'observation_gain')],'fig4b':[(['task','environment'],'age_gap_observation_gain')],'fig4c':[(['task','window_h'],'age_gap_transfer_change'),(['task','window_h','model'],'age_gap_transfer_change')],'fig5a_internal':[(['model'],'brier_error_increase')],'fig5b':[(['model'],'brier_error_increase')],'ext_context':[(['task','admission_source'],'observation_gain')],'ext_transfer':[(['task','window_h'],'gain_change')],'ext_age':[(['task','window_h'],'age_gap_transfer_change')],'ext_reversal':[(['task'],'reversal_fraction')],'ext_calibration_sensitivity_hospitals':[(['model'],'brier_error_increase')]}
 primitive=[]
 for panel,parts in specs.items():
  d=pd.read_csv((STATS if panel=='fig3c_model_hospital' else DATA)/(panel+'.csv.gz'))
  for groupcols,metric in parts:
   for key,g in d.groupby(groupcols,dropna=False):
    if not isinstance(key,tuple):key=(key,)
    v=pd.to_numeric(g[metric],errors='coerce').dropna().to_numpy(float)
    if not len(v):continue
    q=np.quantile(v,[0,.1,.25,.5,.75,.9,1]);primitive.append({'panel':panel,'metric':metric,'group':json.dumps(dict(zip(groupcols,[None if pd.isna(x) else x for x in key])),sort_keys=True,default=lambda x:x.item() if hasattr(x,'item') else str(x)),'n':len(v),'minimum':q[0],'p10':q[1],'q1':q[2],'median':q[3],'q3':q[4],'p90':q[5],'maximum':q[6],'mean':v.mean()})
 save('panel_descriptive_statistics',pd.DataFrame(primitive),stats=True,source=['prepared panel data'],unit='displayed configuration or hospital distribution')
 (STATS/'source_sha256.json').write_text(json.dumps(SOURCES,indent=2),encoding='utf-8');(STATS/'data_manifest.json').write_text(json.dumps(RECORDS,indent=2),encoding='utf-8')
 print('prepared',len(RECORDS),'tables; calibration summary:\n',bs.to_string(index=False));print('matched eligible',len(good),'of',len(mc),'balance',bal.balance_pass.sum(),'of',len(bal))
if __name__=='__main__':main()
