"""eICU-CRD cohort builder.

Reads raw eICU CSV/gz files, applies the same inclusion criteria as
mimic_cohort.py, extracts identical variable names, and writes parquet
files per time window. Used for external validation (experiments 2, 4).
"""

from __future__ import annotations

from pathlib import Path
import shutil
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from tqdm import tqdm

from .feature_groups import LABEL_COLS
from .semantic_events import eicu_vital_events, eicu_lab_events


# ---------------------------------------------------------------------------
# eICU variable name mappings
# ---------------------------------------------------------------------------

# vitalPeriodic column → our feature name
VITAL_COLS = {
    "heartrate":           "hr",
    "systemicsystolic":    "sbp",
    "systemicdiastolic":   "dbp",
    "temperature":         "temp",
    "respiration":         "rr",
    "sao2":                "spo2",
}

# lab labname → our feature name
LAB_NAMES = {
    "creatinine":          "creatinine",
    "lactate":             "lactate",
    "WBC x 1000":          "wbc",
    "Hgb":                 "hgb",
    "sodium":              "sodium",
    "potassium":           "potassium",
    "total bilirubin":     "bilirubin",
    "PT - INR":            "inr",
    "pH":                  "abg_ph",
    "paO2":                "abg_po2",
    "paCO2":               "abg_pco2",
    "troponin - I":        "troponin_i",
    "troponin - T":        "troponin_t",
}

# Antibiotic drug name substrings in medication table
ANTIBIOTIC_KEYWORDS = [
    "penicillin", "cefazolin", "ceftriaxone", "vancomycin",
    "piperacillin", "meropenem", "ciprofloxacin", "metronidazole",
    "azithromycin", "levofloxacin", "ampicillin", "clindamycin",
]

# Vasopressor drug names in medication table
VASOPRESSOR_KEYWORDS = [
    "norepinephrine", "epinephrine", "dopamine", "vasopressin", "phenylephrine",
]

# Diagnosis category keywords in diagnosis table (diagnosisstring)
DX_INFECTION_KEYWORDS = ["sepsis", "infection", "pneumonia", "uti", "bacteremia"]
DX_CARDIO_KEYWORDS = ["cardiac", "heart", "coronary", "myocardial", "arrhythmia"]
DX_RESP_KEYWORDS = ["respiratory", "pulmonary", "ards", "copd", "asthma"]
DX_RENAL_KEYWORDS = ["renal", "kidney", "aki", "ckd"]


def _read_csv(path: Path) -> pd.DataFrame:
    if str(path).endswith(".gz"):
        return pd.read_csv(path, compression="gzip", low_memory=False)
    return pd.read_csv(path, low_memory=False)


def _find(eicu_dir: Path, name: str) -> Path:
    for suffix in ["", ".csv", ".csv.gz"]:
        p = eicu_dir / (name + suffix)
        if p.exists():
            return p
    raise FileNotFoundError(f"Cannot find {name} in {eicu_dir}")


def _read_csv_filtered(
    path: Path,
    filter_col: str,
    filter_ids: set,
    chunksize: int = 200_000,
) -> pd.DataFrame:
    chunks = []
    reader = pd.read_csv(
        path,
        compression="gzip" if str(path).endswith(".gz") else None,
        low_memory=False,
        chunksize=chunksize,
    )
    for chunk in reader:
        if filter_col in chunk.columns:
            sub = chunk[chunk[filter_col].isin(filter_ids)]
            if len(sub) > 0:
                chunks.append(sub)
    return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()


def _flush_shards(buffers: dict, shard_dir: Path) -> None:
    for gid, dfs in buffers.items():
        shard_path = shard_dir / f"{int(gid)}.parquet"
        new_df = pd.concat(dfs, ignore_index=True)
        if shard_path.exists():
            existing = pd.read_parquet(shard_path)
            new_df = pd.concat([existing, new_df], ignore_index=True)
        # Raw eICU drugrate may contain numeric values and text such as "OFF".
        # Preserve the source token; numerical use is explicitly parsed later.
        for column in new_df.select_dtypes(include=['object']).columns:
            new_df[column] = new_df[column].astype('string')
        new_df.to_parquet(shard_path, index=False)


def _read_shard(shard_dir: Path, gid: int) -> pd.DataFrame:
    p = shard_dir / f"{int(gid)}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    return pd.DataFrame()


def _extract_all_windows(arg):
    """一位患者只读取一次三个事件 shard，计算所有合格截点。"""
    stay, time_windows, cache_dir = arg
    sid = stay['patientunitstayid']
    lab = _read_shard(cache_dir / 'lab', sid)
    vital = _read_shard(cache_dir / 'vitalPeriodic', sid)
    medication = _read_shard(cache_dir / 'medication', sid)
    aperiodic = _read_shard(cache_dir / 'vitalAperiodic', sid)
    infusion = _read_shard(cache_dir / 'infusionDrug', sid)
    treatment = _read_shard(cache_dir / 'treatment', sid)
    respiratory = _read_shard(cache_dir / 'respiratoryCare', sid)
    if not lab.empty:
        lab = lab.copy()
        lab['labresultoffset'] = pd.to_numeric(lab.labresultoffset, errors='coerce')
        revised = pd.to_numeric(lab.labresultrevisedoffset, errors='coerce') if 'labresultrevisedoffset' in lab else lab.labresultoffset
        lab['available_offset'] = np.maximum(lab.labresultoffset, revised.fillna(lab.labresultoffset))
    prepared_vitals = eicu_vital_events(vital, aperiodic)
    prepared_labs = eicu_lab_events(lab)
    result = []
    for window_h in time_windows:
        if stay['unitdischargeoffset'] > window_h * 60:
            result.append((window_h, _extract_stay_features(
                stay, window_h, lab, vital, medication, {}, pd.DataFrame(),
                aperiodic, infusion, treatment, respiratory,
                prepared_vitals, prepared_labs)))
    return result


def build_cohort(
    eicu_dir: str,
    time_windows: list[int],
    output_dir: str,
    max_stays: int | None = None,
    chunk_size: int = 200_000,
) -> None:
    """Build eICU cohort and write feature parquets per time window.

    Two-pass design: scan each large file once to build per-stay parquet shards,
    then read shards during feature extraction (no full-table RAM load).

    Args:
        eicu_dir: root directory of eICU-CRD
        time_windows: list of window sizes in hours
        output_dir: directory to write output parquet files
        max_stays: if set, limit to this many stays (for smoke tests)
        chunk_size: rows per chunk when scanning large CSVs
    """
    import gc
    eicu_dir   = Path(eicu_dir)
    output_dir = Path(output_dir)
    cache_dir = output_dir / 'cache_eicu'
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Small tables — load fully
    print("Loading eICU small tables...")
    patient   = _read_csv(_find(eicu_dir, "patient"))
    apache = None
    diagnosis = None  # 最终诊断不进入正式预测数据

    # 同一患者先按明确的 ICU 访次排序，再判定年龄和各截点风险资格。
    patient = patient.sort_values(["uniquepid", "unitvisitnumber", "patientunitstayid"]).drop_duplicates(
        subset="uniquepid", keep="first"
    ).copy()
    patient = patient.dropna(subset=["unitdischargeoffset"])
    patient["los_h"] = patient["unitdischargeoffset"] / 60
    patient["age_num"] = pd.to_numeric(
        patient["age"].astype(str).str.replace("> ", "").str.replace(">", ""),
        errors="coerce",
    )
    patient = patient[patient["age_num"] >= 18].reset_index(drop=True)
    if max_stays is not None:
        patient = patient.head(max_stays)
    print(f"eICU cohort size: {len(patient)}")

    cohort_ids = set(patient.patientunitstayid)
    apache_sofa = {}

    diag_by_stay = {}
    del apache, diagnosis
    gc.collect()

    # Large tables — scan once, shard by patientunitstayid
    large_files = {
        "lab":           _find(eicu_dir, "lab"),
        "vitalPeriodic": _find(eicu_dir, "vitalPeriodic"),
        "medication":    _find(eicu_dir, "medication"),
        "vitalAperiodic": _find(eicu_dir, "vitalAperiodic"),
        "infusionDrug": _find(eicu_dir, "infusionDrug"),
        "treatment": _find(eicu_dir, "treatment"),
        "respiratoryCare": _find(eicu_dir, "respiratoryCare"),
    }

    for table_name, csv_path in large_files.items():
        from .mimic_cohort import _cache_identity, _valid_cache, _write_cache_manifest
        shard_dir = cache_dir / table_name
        identity = _cache_identity(csv_path, cohort_ids, table_name)
        if _valid_cache(shard_dir, identity):
            print(f"  {table_name}: verified event cache, skipping scan")
            continue
        if shard_dir.exists():
            shutil.rmtree(shard_dir)
        shard_dir.mkdir(parents=True)
        print(f"  Scanning {table_name} ({csv_path.name})...")
        buffers: dict[int, list] = {}
        buf_rows = 0
        FLUSH_ROWS = 50_000_000  # eICU post-vital tables fit in RAM; write each stay once
        reader = pd.read_csv(
            csv_path,
            compression="gzip" if str(csv_path).endswith(".gz") else None,
            low_memory=False,
            chunksize=chunk_size,
        )
        for chunk in reader:
            if "patientunitstayid" not in chunk.columns:
                continue
            sub = chunk[chunk["patientunitstayid"].isin(cohort_ids)]
            if sub.empty:
                continue
            for gid, grp in sub.groupby("patientunitstayid"):
                buffers.setdefault(gid, []).append(grp)
            buf_rows += len(sub)
            if buf_rows >= FLUSH_ROWS:
                _flush_shards(buffers, shard_dir)
                buffers = {}
                buf_rows = 0
                gc.collect()
        if buffers:
            _flush_shards(buffers, shard_dir)
        _write_cache_manifest(shard_dir, identity)
        print(f"    done → {shard_dir}")
        gc.collect()

    # 多进程计算按患者独立执行；每位患者只读取一次事件缓存。
    output_dir.mkdir(parents=True, exist_ok=True)
    records = {window: [] for window in time_windows}
    args = ((stay, tuple(time_windows), cache_dir) for _, stay in patient.iterrows())
    with ProcessPoolExecutor(max_workers=16) as pool:
        for result in tqdm(pool.map(_extract_all_windows, args, chunksize=16),
                           total=len(patient), mininterval=10):
            for window_h, row in result:
                records[window_h].append(row)
    for window_h, rows in records.items():
        out_path = output_dir / f"eicu_{window_h}h.parquet"
        pd.DataFrame(rows).to_parquet(out_path, index=False)
        print(f"Saved {len(rows)} stays → {out_path}", flush=True)


def _extract_stay_features(
    stay: pd.Series,
    window_h: int,
    lab: pd.DataFrame,
    vital: pd.DataFrame,
    medication: pd.DataFrame,
    apache_sofa: dict,
    diagnosis: pd.DataFrame,
    aperiodic: pd.DataFrame | None = None,
    infusion: pd.DataFrame | None = None,
    treatment: pd.DataFrame | None = None,
    respiratory: pd.DataFrame | None = None,
    prepared_vitals: pd.DataFrame | None = None,
    prepared_labs: pd.DataFrame | None = None,
) -> dict:
    """All DataFrames are pre-filtered to this stay only."""
    stay_id = stay["patientunitstayid"]
    window_min = window_h * 60  # convert to minutes

    # Ensure expected columns exist on empty DataFrames to avoid KeyError
    if lab.empty:
        lab = pd.DataFrame(columns=["labresultoffset", "labresultrevisedoffset", "available_offset", "labname", "labresult"])
    if vital.empty:
        vital = pd.DataFrame(columns=["observationoffset", "systemicmean"] + list(VITAL_COLS.keys()))
    if medication.empty:
        medication = pd.DataFrame(columns=["medicationid", "drugorderoffset", "drugstartoffset", "drugname"])
    aperiodic = aperiodic if aperiodic is not None else pd.DataFrame()
    infusion = infusion if infusion is not None else pd.DataFrame()
    treatment = treatment if treatment is not None else pd.DataFrame()
    respiratory = respiratory if respiratory is not None else pd.DataFrame()

    row: dict = {
        "stay_id": stay_id,
        "subject_id": stay["uniquepid"],
        "hospital_id": stay.get("hospitalid", np.nan),
        "window_h": window_h,
    }

    # --- Disease-state features ---
    row["age"] = float(stay["age_num"])
    gender = str(stay.get("gender", "")).upper()
    row["gender"] = (1 if gender in ("MALE", "M") else
                     0 if gender in ("FEMALE", "F") else np.nan)
    row["admission_source"] = _encode_admission_source(str(stay.get("unitadmitsource", "")))

    # Source-specific wide/long layouts resolve to the same concept-by-time unit.
    vital_events = prepared_vitals if prepared_vitals is not None else eicu_vital_events(vital, aperiodic)
    eligible_vitals = vital_events.loc[
        vital_events.measurement_time.ge(0) & vital_events.available_time.lt(window_min)]
    for feat in VITAL_COLS.values():
        sub = eligible_vitals.loc[eligible_vitals.concept.eq(feat)].sort_values('available_time')
        row[f'{feat}_first'] = float(sub.value.iloc[0]) if len(sub) else np.nan

    lab = lab.copy()
    if not lab.empty:
        lab['labresultoffset'] = pd.to_numeric(lab.labresultoffset, errors='coerce')
        revised = pd.to_numeric(lab.labresultrevisedoffset, errors='coerce') if 'labresultrevisedoffset' in lab else lab.labresultoffset
        lab['available_offset'] = np.maximum(lab.labresultoffset, revised.fillna(lab.labresultoffset))
    lab_events = prepared_labs if prepared_labs is not None else eicu_lab_events(lab)
    eligible_labs = lab_events.loc[
        lab_events.measurement_time.ge(0) & lab_events.available_time.lt(window_min)]
    for feat in ('creatinine','lactate','wbc','hgb','sodium','potassium','bilirubin','inr'):
        sub = eligible_labs.loc[eligible_labs.concept.eq(feat)].sort_values('available_time')
        row[f'{feat}_first'] = float(sub.value.iloc[0]) if len(sub) else np.nan

    # --- Observation-behaviour features ---
    for wh in [3, 6, 12, 18, 24]:
        wmin = wh * 60
        if wh > window_h:
            row[f"vitals_count_{wh}h"] = np.nan
            row[f"labs_count_{wh}h"] = np.nan
            row[f"creatinine_repeat_{wh}h"] = np.nan
            row[f"lactate_repeat_{wh}h"] = np.nan
            if wh == 6:
                row["has_lactate_6h"] = np.nan
                row["has_creatinine_6h"] = np.nan
                row["orders_count_6h"] = np.nan
            if wh == 24:
                for k in ["abg_count_24h", "orders_count_24h",
                          "has_abg_24h", "has_troponin_24h"]:
                    row[k] = np.nan
            continue

        vit_w = eligible_vitals.loc[eligible_vitals.available_time.lt(wmin)]
        lab_w = eligible_labs.loc[eligible_labs.available_time.lt(wmin)]

        row[f"vitals_count_{wh}h"] = int(len(vit_w))
        row[f"labs_count_{wh}h"] = int(len(lab_w))

        cr_w = lab_w.loc[lab_w.concept.eq("creatinine")]
        row[f"creatinine_repeat_{wh}h"] = max(0, len(cr_w) - 1)
        lact_w = lab_w.loc[lab_w.concept.eq("lactate")]
        row[f"lactate_repeat_{wh}h"] = max(0, len(lact_w) - 1)

        if wh == 6:
            row["has_lactate_6h"] = int(len(lact_w) > 0)
            row["has_creatinine_6h"] = int(len(cr_w) > 0)
            med_w = medication[
                (medication["drugstartoffset"] >= 0) &
                (medication["drugstartoffset"] < wmin) &
                (medication["drugorderoffset"] < wmin)
            ] if not medication.empty else medication
            row["orders_count_6h"] = int(med_w.medicationid.nunique()) if 'medicationid' in med_w else int(len(med_w))

    lab_24 = eligible_labs.loc[eligible_labs.available_time.lt(min(1440, window_min))]
    row['abg_count_24h'] = int(lab_24.concept.isin(('abg_ph','abg_po2','abg_pco2')).sum())
    row['has_abg_24h'] = int(row['abg_count_24h'] > 0)
    row['has_troponin_24h'] = int(lab_24.concept.isin(('troponin_i','troponin_t')).any())

    # 24h 命名为历史兼容；治疗与处方只使用预测截点之前的信息。
    med_24 = medication[
        (medication["drugstartoffset"] >= 0) &
        (medication["drugstartoffset"] < min(1440, window_min)) &
        (medication["drugorderoffset"] < min(1440, window_min))
    ] if not medication.empty else medication
    row["orders_count_24h"] = int(med_24.medicationid.nunique()) if 'medicationid' in med_24 else int(len(med_24))

    # --- Mixed features (24h) ---
    drug_names = med_24["drugname"].str.lower().fillna("")
    row["antibiotics_24h"] = int(
        drug_names.str.contains("|".join(ANTIBIOTIC_KEYWORDS), na=False).any()
    )
    if not infusion.empty:
        infusion_offset = pd.to_numeric(infusion.infusionoffset, errors='coerce')
        infusion_name = infusion.drugname.astype(str).str.lower()
        active_rate = (pd.to_numeric(infusion.drugrate,errors='coerce').gt(0) |
                       pd.to_numeric(infusion.infusionrate,errors='coerce').gt(0))
        row['vasopressors_24h'] = int((infusion_offset.ge(0) & infusion_offset.lt(min(1440,window_min)) &
            infusion_name.str.contains('|'.join(VASOPRESSOR_KEYWORDS),na=False) & active_rate).any())
    else:
        row['vasopressors_24h'] = 0
    if not treatment.empty:
        treatment_offset = pd.to_numeric(treatment.treatmentoffset, errors='coerce')
        treatment_name = treatment.treatmentstring.astype(str).str.lower()
        invasive = treatment_name.str.contains('mechanical ventilation',na=False) & ~treatment_name.str.contains('non-invasive',na=False)
        row['mechanical_ventilation_24h'] = int((treatment_offset.ge(0) & treatment_offset.lt(min(1440,window_min)) & invasive).any())
    else:
        row['mechanical_ventilation_24h'] = 0

    # --- Labels ---
    row.update(_extract_labels(stay, stay_id, lab, vital, medication, window_min,
                               infusion, treatment, respiratory, aperiodic))
    return row


def _compute_deterioration(vital: pd.DataFrame, window_min: int,
                           discharge_offset: float,
                           aperiodic: pd.DataFrame | None = None) -> float:
    """Exploratory MAP-only deterioration using invasive and cuff channels."""
    parts=[]
    for frame,column,priority in ((vital,'systemicmean',1),
                                  (aperiodic,'noninvasivemean',0)):
        if frame is None or frame.empty or column not in frame:
            continue
        x=pd.DataFrame({'time':pd.to_numeric(frame.observationoffset,errors='coerce'),
                        'value':pd.to_numeric(frame[column],errors='coerce'),
                        'priority':priority})
        parts.append(x)
    if not parts:return np.nan
    obs=pd.concat(parts,ignore_index=True)
    obs=obs.loc[obs.time.ge(0)&obs.value.between(20,250)].sort_values(
        ['time','priority']).drop_duplicates('time')
    pre_start=max(0,window_min-360)
    post_end=window_min+1440
    pre=obs.loc[obs.time.ge(pre_start)&obs.time.lt(window_min),'value']
    post=obs.loc[obs.time.ge(window_min)&obs.time.lt(post_end),'value']
    if len(pre) and len(post) and float(pre.median())>=70 and float(post.min())<65:
        return 1.0
    return 0.0 if len(pre) and len(post) and discharge_offset>=post_end else np.nan


def _extract_labels(
    stay: pd.Series,
    stay_id: int,
    lab: pd.DataFrame,
    vital: pd.DataFrame,
    medication: pd.DataFrame,
    window_min: int,
    infusion: pd.DataFrame | None = None,
    treatment: pd.DataFrame | None = None,
    respiratory: pd.DataFrame | None = None,
    aperiodic: pd.DataFrame | None = None,
) -> dict:
    """All DataFrames are pre-filtered to this stay only."""
    unit_status = str(stay.get("unitdischargestatus", "")).lower()
    hosp_status = str(stay.get("hospitaldischargestatus", "")).lower()
    icu_mort = int(unit_status == "expired") if unit_status in ("expired", "alive") else np.nan
    hosp_mort = int(hosp_status == "expired") if hosp_status in ("expired", "alive") else np.nan
    inhosp_mort = hosp_mort if pd.notna(stay.get("hospitaldischargeoffset")) and stay["hospitaldischargeoffset"] > window_min else np.nan

    cr_all = lab[lab["labname"] == "creatinine"].copy() if not lab.empty else lab
    aki = np.nan
    pre = post = pd.DataFrame()
    if len(cr_all):
        cr_all["labresult"] = pd.to_numeric(cr_all["labresult"], errors="coerce")
        cr_all = cr_all.loc[cr_all.labresult.gt(0)].sort_values("labresultoffset")
        pre = cr_all[(cr_all["available_offset"] >= 0) & (cr_all["available_offset"] < window_min)]
        post = cr_all[(cr_all["labresultoffset"] > window_min) & (cr_all["labresultoffset"] <= window_min + 2880)]
        if len(pre) and len(post):
            baseline = float(pre.iloc[-1]["labresult"])
            peak = float(post.labresult.max())
            if (peak - baseline >= 0.3) or (peak >= 1.5 * baseline):
                aki = 1.0
            elif stay["unitdischargeoffset"] >= window_min + 2880:
                aki = 0.0

    sep_det = _compute_deterioration(vital, window_min, stay["unitdischargeoffset"],aperiodic)

    infusion = infusion if infusion is not None else pd.DataFrame()
    treatment = treatment if treatment is not None else pd.DataFrame()
    respiratory = respiratory if respiratory is not None else pd.DataFrame()
    followup_end = window_min + 1440
    vaso_start = False
    if not infusion.empty:
        drug = infusion.drugname.astype(str).str.lower()
        offset = pd.to_numeric(infusion.infusionoffset, errors='coerce')
        active_rate=(pd.to_numeric(infusion.drugrate,errors='coerce').gt(0) |
                     pd.to_numeric(infusion.infusionrate,errors='coerce').gt(0))
        relevant = infusion.loc[drug.str.contains('|'.join(VASOPRESSOR_KEYWORDS), na=False) & active_rate].copy()
        relevant['offset'] = offset.loc[relevant.index]
        for _, part in relevant.groupby(relevant.drugname.str.lower()):
            before = part.offset.between(max(0,window_min-360),window_min,inclusive='left').any()
            after = part.offset.between(window_min,followup_end,inclusive='right').any()
            vaso_start |= bool(after and not before)
    vent_start = False
    if not respiratory.empty and {'ventstartoffset','airwaytype'}.issubset(respiratory.columns):
        starts = pd.to_numeric(respiratory.ventstartoffset, errors='coerce')
        airway = respiratory.airwaytype.astype(str).str.lower()
        invasive_airway = airway.str.contains(
            'oral ett|nasal ett|tracheostomy|double-lumen tube|cricothyrotomy',
            regex=True, na=False)
        # A positive ventstartoffset without an invasive airway is not proof of
        # invasive ventilation; the raw table often omits airwaytype.
        vent_start = bool((starts.gt(window_min) & starts.le(followup_end) & invasive_airway).any())
    if not vent_start and not treatment.empty:
        offset = pd.to_numeric(treatment.treatmentoffset, errors='coerce')
        name = treatment.treatmentstring.astype(str).str.lower()
        invasive = name.str.contains('mechanical ventilation',na=False) & ~name.str.contains('non-invasive',na=False)
        vent_start = bool((offset.gt(window_min) & offset.le(followup_end) & invasive).any() and
                          not (offset.ge(0) & offset.le(window_min) & invasive).any())
    esc = 1.0 if vaso_start or vent_start else (0.0 if stay['unitdischargeoffset'] >= followup_end else np.nan)

    def reason(value,proposed):return '' if pd.notna(value) else proposed
    aki_reason=('missing_baseline_creatinine' if cr_all.empty or not len(pre) else
                'missing_followup_creatinine' if not len(post) else 'incomplete_48h_followup')
    det_reason=('incomplete_24h_followup' if stay['unitdischargeoffset']<window_min+1440 else
                'missing_map_baseline_or_followup')
    return {
        "icu_mortality": icu_mort,
        "inhosp_mortality": inhosp_mort,
        "aki": aki,
        "deterioration": sep_det,
        "escalation": esc,
        "icu_mortality_unknown_reason":reason(icu_mort,'missing_icu_discharge_status'),
        "inhosp_mortality_unknown_reason":reason(inhosp_mort,'missing_or_pre_cutoff_hospital_discharge'),
        "aki_unknown_reason":reason(aki,aki_reason),
        "deterioration_unknown_reason":reason(sep_det,det_reason),
        "escalation_unknown_reason":reason(esc,'incomplete_24h_followup'),
    }


def _compute_apache_proxy_sofa(apache: pd.DataFrame) -> dict[int, float]:
    """Map APACHE IV score to a proxy SOFA score (linear: APACHE/5, capped at 24)."""
    if "apachescore" not in apache.columns:
        return {}
    valid = apache[["patientunitstayid", "apachescore"]].dropna()
    valid = valid.drop_duplicates(subset="patientunitstayid", keep="first")
    valid["sofa_proxy"] = (valid["apachescore"] / 5).clip(upper=24)
    return valid.set_index("patientunitstayid")["sofa_proxy"].to_dict()


def _encode_admission_source(loc: str) -> int:
    loc = loc.lower()
    if "emergency" in loc or "ed" in loc:
        return 1
    if "transfer" in loc or "other hospital" in loc:
        return 2
    if "elective" in loc or "operating" in loc:
        return 3
    return 0
