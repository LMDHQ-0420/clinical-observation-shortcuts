"""Rebuild POE index, full raw event caches, and landmark cohorts independently.

The frozen historical patient split is an explicit separate input. A clean
raw-only build produces all cohorts without a prior processed directory.
"""
from __future__ import annotations
import argparse
import fcntl
import os
import json
import subprocess
import sys
from pathlib import Path
import pandas as pd
from src.formal.identity import file_hash
from src.formal.splits import extend_frozen_registry

ROOT=Path(__file__).resolve().parents[1]
WINDOWS=(3,6,12,18,24)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output-dir',type=Path,default=ROOT/'data/processed/landmark_v3_staging')
    p.add_argument('--frozen-split-registry',type=Path,default=None)
    p.add_argument('--dataset',choices=('mimic','eicu','both'),default='both')
    p.add_argument('--config',type=Path,default=ROOT/'configs/default.yaml')
    a=p.parse_args()
    output=a.output_dir.resolve();output.mkdir(parents=True,exist_ok=True)
    if a.dataset in ('mimic','both'):
        subprocess.run([sys.executable,str(ROOT/'scripts/build_poe_times.py'),
            '--config',str(a.config.resolve()),'--output',str(output/'poe_order_times.parquet')],
            cwd=ROOT,check=True)
    subprocess.run([sys.executable,str(ROOT/'scripts/build_cohort.py'),
        '--config',str(a.config.resolve()),'--dataset',a.dataset,'--output-dir',str(output)],
        cwd=ROOT,check=True)
    datasets=('mimic_iv','eicu') if a.dataset=='both' else ('mimic_iv',) if a.dataset=='mimic' else ('eicu',)
    outputs={}
    for dataset in datasets:
        for window in WINDOWS:
            path=output/f'{dataset}_{window}h.parquet'
            if not path.is_file():raise FileNotFoundError(path)
            frame=pd.read_parquet(path)
            if frame.stay_id.isna().any() or frame.stay_id.duplicated().any():
                raise ValueError(f'Invalid cohort index: {path}')
            outputs[path.name]={'n':len(frame),'sha256':file_hash(path)}
        cache=output/('cache_mimic' if dataset=='mimic_iv' else 'cache_eicu')
        expected=('chartevents','labevents','prescriptions','inputevents','procedureevents') if dataset=='mimic_iv' else (
            'lab','vitalPeriodic','vitalAperiodic','medication','infusionDrug','treatment','respiratoryCare')
        for table in expected:
            manifest=cache/table/'manifest.json'
            if not manifest.is_file() or json.loads(manifest.read_text()).get('status')!='complete':
                raise ValueError(f'Missing verified raw event cache: {manifest}')
            outputs[f'{cache.name}/{table}']={'manifest_sha256':file_hash(manifest)}
    if a.frozen_split_registry:
        if 'mimic_iv' not in datasets:raise ValueError('MIMIC cohort required to extend frozen split')
        registry=extend_frozen_registry(a.frozen_split_registry.resolve(),
            output/'mimic_iv_3h.parquet',output/'split_registry.parquet')
        outputs['split_registry.parquet']={'n':len(registry),'sha256':file_hash(output/'split_registry.parquet'),
            'historical_source':str(a.frozen_split_registry.resolve())}
    manifest_path=output/'raw_rebuild_manifest.json'
    with (output/'raw_rebuild_manifest.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        previous=json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
        combined_outputs={**previous.get('outputs',{}),**outputs}
        combined_datasets=sorted(set(previous.get('datasets',()))|set(datasets))
        manifest={'build_version':'raw-landmarks-v3','datasets':combined_datasets,
            'outputs':combined_outputs,
            'frozen_split_source':str(a.frozen_split_registry.resolve()) if a.frozen_split_registry
                                  else previous.get('frozen_split_source'),
            'raw_only_without_prior_processed_supported':True}
        temporary=manifest_path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
        os.replace(temporary,manifest_path)
    print('raw rebuild verified',len(combined_outputs),'artifacts',flush=True)

if __name__=='__main__':main()
