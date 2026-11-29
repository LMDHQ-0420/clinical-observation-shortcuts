"""Package only reviewed, aggregate v3 evidence and source code for sharing."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

import pandas as pd

from src.data.semantic_events import MIMIC_LAB_CONCEPTS, MIMIC_VITALS

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_FILES = (
    'outputs/analysis_protocol.json',
    'outputs/feature_contract.csv',
    'outputs/field_dictionary_identity.json',
    'outputs/source_error_audit.csv',
    'outputs/repair_data_impact.csv',
    'outputs/data_impact.csv',
    'outputs/endpoint_eligibility.csv',
    'outputs/unknown_reason_summary.csv',
    'outputs/retrain_plan.csv.gz',
    'outputs/exp1/config_summary.csv.gz',
    'outputs/exp2/matched_task_balance.csv.gz',
    'outputs/exp2/matched_task_balance_covariates.csv.gz',
    'outputs/exp2/state_control_summary.csv.gz',
    'outputs/exp3/transfer_summary.csv.gz',
    'outputs/exp3/transfer_components.csv.gz',
    'outputs/exp4/age_gap_summary.csv.gz',
    'outputs/exp4/age_transfer_summary.csv.gz',
    'outputs/exp5/hospital_summary.csv.gz',
    'outputs/exp5/calibration_maps.csv.gz',
    'outputs/exp5/calibration_summary.csv.gz',
    'outputs/validation_report.json',
    'outputs/data_source_manifest.json',
    'outputs/fig_history_audit.json',
    'outputs/fig_checksum_before.txt',
    'outputs/landmark_v3_final_report.md',
    'outputs/baseline_exp1_config_summary.csv.gz',
    'outputs/baseline_exp2_state_control_summary.csv.gz',
    'outputs/baseline_exp3_transfer_summary.csv.gz',
    'outputs/baseline_exp4_age_transfer_summary.csv.gz',
    'outputs/baseline_exp5_hospital_summary.csv.gz',
    'outputs/baseline_exp5_probability_summary.csv.gz',
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path,
                        default=ROOT/'outputs/landmark_v3_public_evidence.zip')
    args = parser.parse_args()
    report = json.loads((ROOT/'outputs/validation_report.json').read_text())
    if report.get('status') != 'complete':
        raise ValueError('A complete formal validation report is required')
    files: dict[str, bytes] = {}

    def put(name: str, payload: bytes) -> None:
        if name in files:
            raise ValueError(f'duplicate package member: {name}')
        files[name] = payload

    for folder in ('src', 'scripts', 'tests'):
        for path in sorted((ROOT/folder).rglob('*.py')):
            put(str(path.relative_to(ROOT)), path.read_bytes())
    for name in ('configs/default.yaml', 'configs/analysis_protocol.json',
                 'docs/audit/result_schema.md', 'requirements.txt'):
        path = ROOT/name
        if path.is_file():
            put(name, path.read_bytes())
    for name in SUMMARY_FILES:
        path = ROOT/name
        if not path.is_file():
            raise FileNotFoundError(f'missing public summary: {path}')
        put(name, path.read_bytes())

    # Hospital-level records and patient-level calibration predictions stay local.
    bins = pd.read_csv(ROOT/'outputs/exp5/calibration_bins.csv.gz')
    pooled = bins.loc[bins.scope.eq('pooled')]
    if pooled.empty:
        raise ValueError('pooled calibration bins missing')
    put('outputs/exp5/calibration_bins_pooled.csv',
        pooled.to_csv(index=False, float_format='%.17g').encode())

    raw = ROOT/'data/raw/mimic_iv/mimic-iv-2.2'
    item_ids = set(MIMIC_VITALS) | {220739, 223900, 223901, 220052, 220181,
                                   225312, 221214, 227680, 225459, 229581,
                                   225792, 225794, 221906, 221289, 221749,
                                   222315, 221662}
    items = pd.read_csv(raw/'icu/d_items.csv.gz')
    labs = pd.read_csv(raw/'hosp/d_labitems.csv.gz')
    put('dictionary_excerpt/mimic_iv_2_2_d_items.csv',
        items.loc[items.itemid.isin(item_ids),
                  ['itemid', 'label', 'linksto', 'category', 'unitname']]
        .sort_values('itemid').to_csv(index=False).encode())
    put('dictionary_excerpt/mimic_iv_2_2_d_labitems.csv',
        labs.loc[labs.itemid.isin(MIMIC_LAB_CONCEPTS),
                 ['itemid', 'label', 'fluid', 'category']]
        .sort_values('itemid').to_csv(index=False).encode())

    commit = subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip()
    manifest = {
        'protocol_id': report['protocol_id'], 'commit': commit,
        'validation_status': report['status'],
        'contains_patient_level_rows': False,
        'contains_model_weights_or_patient_probabilities': False,
        'files': {name: {'sha256': digest(payload), 'bytes': len(payload)}
                  for name, payload in sorted(files.items())},
    }
    put('RELEASE_MANIFEST.json', (json.dumps(manifest, ensure_ascii=False, indent=2)+'\n').encode())
    readme = (
        'Landmark v3 public evidence package\n\n'
        'The source tree, protocol, synthetic tests, source dictionary excerpt, '
        'aggregate experiment tables, audit summaries and validation report are included.\n'
        'Patient records, true patient keys, full matching pairs, patient probabilities '
        'and model weights remain only in the local formal outputs.\n'
        'Source and summary hashes are in RELEASE_MANIFEST.json; SHA256SUMS.txt lists all other members.\n'
    )
    put('README.txt', readme.encode())
    checksums = ''.join(f'{digest(payload)}  {name}\n'
                        for name, payload in sorted(files.items()))
    put('SHA256SUMS.txt', checksums.encode())
    destination = args.output.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix+'.tmp')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED,
                         compresslevel=9, allowZip64=False) as archive:
        for name, payload in sorted(files.items()):
            archive.writestr(name, payload)
    if temporary.stat().st_size > 20*1024*1024:
        temporary.unlink()
        raise ValueError('public package exceeds 20 MiB')
    temporary.replace(destination)
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() is not None or any(archive.read(name) != payload for name, payload in files.items()):
            raise ValueError('public ZIP failed content validation')
    print(f'public package: {destination} ({destination.stat().st_size} bytes, {len(files)} members)')


if __name__ == '__main__':
    main()
