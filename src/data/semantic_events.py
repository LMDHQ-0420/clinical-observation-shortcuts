"""Shared event semantics for source-specific ICU measurements and therapy.

Counts are valid physiological concept-by-measurement-time observations, not
CSV rows. The same concept at the same recorded time counts once, irrespective
of duplicate rows or monitoring channel.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

VITAL_RANGES = {
    'hr': (20, 300), 'sbp': (30, 300), 'dbp': (10, 200),
    'temp': (25, 45), 'rr': (3, 80), 'spo2': (30, 100),
}
MIMIC_VITALS = {
    220045: ('hr', 0), 220179: ('sbp', 0), 220050: ('sbp', 1),
    220180: ('dbp', 0), 220051: ('dbp', 1),
    223762: ('temp', 0), 223761: ('temp', 1), 226329: ('temp', 2),
    220210: ('rr', 0), 224690: ('rr', 1), 220277: ('spo2', 0),
}
EICU_PERIODIC = {
    'heartrate': 'hr', 'systemicsystolic': 'sbp',
    'systemicdiastolic': 'dbp', 'temperature': 'temp',
    'respiration': 'rr', 'sao2': 'spo2',
}
EICU_APERIODIC = {'noninvasivesystolic': 'sbp', 'noninvasivediastolic': 'dbp'}


def _valid(frame: pd.DataFrame, time_col: str) -> pd.DataFrame:
    if frame.empty:
        return frame
    lo = frame.concept.map(lambda x: VITAL_RANGES[x][0])
    hi = frame.concept.map(lambda x: VITAL_RANGES[x][1])
    frame = frame.loc[frame.value.between(lo, hi) & frame[time_col].notna()].copy()
    return frame.sort_values([time_col, 'concept', 'priority']).drop_duplicates(
        ['concept', time_col], keep='first').reset_index(drop=True)


def mimic_vital_events(chartevents: pd.DataFrame) -> pd.DataFrame:
    columns = ['concept', 'measurement_time', 'available_time', 'value', 'priority']
    if chartevents.empty:
        return pd.DataFrame(columns=columns)
    sub = chartevents.loc[chartevents.itemid.isin(MIMIC_VITALS)].copy()
    if sub.empty:
        return pd.DataFrame(columns=columns)
    sub['concept'] = sub.itemid.map(lambda x: MIMIC_VITALS[x][0])
    sub['priority'] = sub.itemid.map(lambda x: MIMIC_VITALS[x][1])
    sub['value'] = pd.to_numeric(sub.valuenum, errors='coerce')
    is_f = sub.itemid.eq(223761)
    sub.loc[is_f, 'value'] = (sub.loc[is_f, 'value'] - 32) * 5 / 9
    sub['measurement_time'] = pd.to_datetime(sub.charttime, errors='coerce')
    sub['available_time'] = pd.to_datetime(sub.available_time, errors='coerce')
    sub = sub.loc[sub.available_time.notna() & sub.measurement_time.le(sub.available_time)]
    raw = sub[columns].copy()
    lo = raw.concept.map(lambda x: VITAL_RANGES[x][0])
    hi = raw.concept.map(lambda x: VITAL_RANGES[x][1])
    return raw.loc[raw.value.between(lo, hi) & raw.measurement_time.notna()].reset_index(drop=True)


def eicu_vital_events(periodic: pd.DataFrame, aperiodic: pd.DataFrame) -> pd.DataFrame:
    columns = ['concept', 'measurement_time', 'available_time', 'value', 'priority']
    parts = []
    for frame, mapping, priority in ((periodic, EICU_PERIODIC, 1),
                                      (aperiodic, EICU_APERIODIC, 0)):
        if frame.empty:
            continue
        cols = [c for c in mapping if c in frame.columns]
        if not cols:
            continue
        x = frame[['observationoffset', *cols]].melt(
            id_vars='observationoffset', value_vars=cols, var_name='source', value_name='value')
        x['concept'] = x.source.map(mapping)
        x['measurement_time'] = pd.to_numeric(x.observationoffset, errors='coerce')
        x['available_time'] = x.measurement_time
        x['value'] = pd.to_numeric(x.value, errors='coerce')
        x['priority'] = priority
        parts.append(x[columns])
    return _valid(pd.concat(parts, ignore_index=True), 'measurement_time') if parts else pd.DataFrame(columns=columns)


def completed_gcs(chartevents: pd.DataFrame) -> pd.DataFrame:
    """Only same-charttime, complete, valid, non-intubated GCS assessments."""
    cols = ['charttime', 'available_time', 'total']
    if chartevents.empty:
        return pd.DataFrame(columns=cols)
    ids = {220739: (1, 4), 223900: (1, 5), 223901: (1, 6)}
    d = chartevents.loc[chartevents.itemid.isin(ids)].copy()
    if d.empty:
        return pd.DataFrame(columns=cols)
    d['valuenum'] = pd.to_numeric(d.valuenum, errors='coerce')
    valid = d.valuenum.ge(d.itemid.map(lambda x: ids[x][0])) & d.valuenum.le(d.itemid.map(lambda x: ids[x][1]))
    if 'value' in d:
        invalid_text = d.value.astype(str).str.contains(
            'intubat|ett|et/trach|unable|not assess|sedat|no response-ett', case=False, regex=True)
        valid &= ~invalid_text
    d = d.loc[valid & d.charttime.notna() & d.available_time.notna()].copy()
    if d.empty:
        return pd.DataFrame(columns=cols)
    d = d.sort_values(['charttime', 'available_time']).drop_duplicates(
        ['charttime', 'itemid'], keep='first')
    g = d.groupby('charttime', sort=True)
    out = g.agg(n=('itemid', 'nunique'), total=('valuenum', 'sum'),
                available_time=('available_time', 'max')).reset_index()
    return out.loc[out.n.eq(3), cols].reset_index(drop=True)


def new_episode_after_cutoff(events: pd.DataFrame, cutoff, followup_end,
                             *, gap=pd.Timedelta(hours=1)) -> bool:
    """True for a new support class after cutoff; overlapping/adjacent records merge."""
    if events.empty:
        return False
    d = events.dropna(subset=['start', 'end', 'support']).copy()
    d = d.loc[d.end.gt(d.start)].sort_values(['support', 'start', 'end'])
    for _, part in d.groupby('support'):
        episode_start = episode_end = None
        for row in part.itertuples(index=False):
            if episode_end is None or row.start > episode_end + gap:
                if episode_start is not None and episode_start > cutoff and episode_start <= followup_end:
                    return True
                episode_start, episode_end = row.start, row.end
            else:
                episode_end = max(episode_end, row.end)
        if episode_start is not None and episode_start > cutoff and episode_start <= followup_end:
            return True
    return False

MIMIC_LAB_CONCEPTS = {
    50912: 'creatinine', 50813: 'lactate', 51301: 'wbc', 51222: 'hgb',
    50983: 'sodium', 50971: 'potassium', 50885: 'bilirubin', 51237: 'inr',
    50820: 'abg_ph', 50821: 'abg_po2', 50818: 'abg_pco2',
    51002: 'troponin_i', 51003: 'troponin_t',
}
EICU_LAB_CONCEPTS = {
    'creatinine': 'creatinine', 'lactate': 'lactate', 'WBC x 1000': 'wbc',
    'Hgb': 'hgb', 'sodium': 'sodium', 'potassium': 'potassium',
    'total bilirubin': 'bilirubin', 'PT - INR': 'inr',
    'pH': 'abg_ph', 'paO2': 'abg_po2', 'paCO2': 'abg_pco2',
    'troponin - I': 'troponin_i', 'troponin - T': 'troponin_t',
}


LAB_NONNEGATIVE = {'lactate','wbc','bilirubin','troponin_i','troponin_t'}
LAB_POSITIVE = set(MIMIC_LAB_CONCEPTS.values()) - LAB_NONNEGATIVE


def _valid_lab_values(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:return frame
    nonnegative=frame.concept.isin(LAB_NONNEGATIVE) & frame.value.ge(0)
    positive=frame.concept.isin(LAB_POSITIVE) & frame.value.gt(0)
    return frame.loc[nonnegative|positive].copy()


def mimic_lab_events(labevents: pd.DataFrame) -> pd.DataFrame:
    columns = ['concept', 'measurement_time', 'available_time', 'value']
    if labevents.empty:
        return pd.DataFrame(columns=columns)
    d = labevents.loc[labevents.itemid.isin(MIMIC_LAB_CONCEPTS)].copy()
    d['concept'] = d.itemid.map(MIMIC_LAB_CONCEPTS)
    d['measurement_time'] = pd.to_datetime(d.charttime, errors='coerce')
    d['available_time'] = pd.to_datetime(d.available_time, errors='coerce')
    d['value'] = pd.to_numeric(d.valuenum, errors='coerce')
    d = d.loc[d.value.notna() & d.measurement_time.notna() & d.available_time.notna()
              & d.measurement_time.le(d.available_time)]
    return _valid_lab_values(d[columns]).sort_values(['measurement_time', 'concept', 'available_time']).reset_index(drop=True)


def eicu_lab_events(lab: pd.DataFrame) -> pd.DataFrame:
    columns = ['concept', 'measurement_time', 'available_time', 'value']
    if lab.empty:
        return pd.DataFrame(columns=columns)
    d = lab.loc[lab.labname.isin(EICU_LAB_CONCEPTS)].copy()
    d['concept'] = d.labname.map(EICU_LAB_CONCEPTS)
    d['measurement_time'] = pd.to_numeric(d.labresultoffset, errors='coerce')
    d['available_time'] = pd.to_numeric(d.available_offset, errors='coerce')
    d['value'] = pd.to_numeric(d.labresult, errors='coerce')
    d = d.loc[d.value.notna() & d.measurement_time.notna() & d.available_time.notna()
              & d.measurement_time.le(d.available_time)]
    return _valid_lab_values(d[columns]).sort_values(['measurement_time', 'concept', 'available_time']).drop_duplicates(
        ['concept', 'measurement_time']).reset_index(drop=True)
