"""Reapply frozen source calibrators and calculate AUROC/Brier in memory.

Patient identifiers and probabilities are read from restricted formal artifacts,
used only during this process, and never written under fig/.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata

TASKS = ["icu_mortality", "inhosp_mortality", "aki", "deterioration", "escalation"]
MODELS = ["lr", "rf", "xgb", "lgbm", "mlp"]
SEEDS = [42, 43, 44, 45, 46]
SETS = ["clinical_state_treatment", "full_model"]


def metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    if not len(y) or not np.isfinite(p).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Incomplete frozen prediction")
    brier = float(np.mean((p - y) ** 2))
    positives = int(y.sum())
    if positives == 0 or positives == len(y):
        return np.nan, brier
    ranks = rankdata(p, method="average")
    auc = float((ranks[y.astype(bool)].sum() - positives * (positives + 1) / 2) /
                (positives * (len(y) - positives)))
    return auc, brier


def map_probability(raw, intercept, slope, clip):
    return expit(intercept + slope * logit(np.clip(np.asarray(raw, dtype=float),
                                               clip, 1 - clip)))


def load_pair(output_root, mapping, task, model, seed, dataset):
    arrays = {}
    for predictor in SETS:
        key = (task, model, 24, seed, predictor)
        rule = mapping.loc[key]
        map_path = output_root / rule.mapping_path
        with map_path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != rule.mapping_file_sha256:
            raise ValueError(f"Frozen calibration map checksum mismatch: {map_path}")
        frozen = json.loads(map_path.read_text())
        if frozen["calibration_id"] != rule.calibration_id:
            raise ValueError("Calibration identity mismatch")
        path = output_root / "calibration" / task / "24h" / model / f"seed{seed}" / (
            predictor + "_" + dataset + "_predictions.csv.gz")
        data = pd.read_csv(path, dtype={"subject_id": str},
                           usecols=["subject_id", "stay_id", "hospital_id", "y_true",
                                    "probability_raw", "probability_calibrated",
                                    "fit_id", "calibration_id"])
        if not data.fit_id.eq(rule.fit_id).all() or not data.calibration_id.eq(rule.calibration_id).all():
            raise ValueError(f"Frozen prediction identity mismatch: {path}")
        clip = 1e-6 if pd.isna(rule.probability_clip) else float(rule.probability_clip)
        calculated = map_probability(data.probability_raw, rule.intercept, rule.slope,
                                     clip)
        if not np.allclose(calculated, data.probability_calibrated, atol=1e-12):
            raise ValueError(f"Frozen calibrated probability mismatch: {path}")
        arrays[predictor] = (data, calculated)
    ref, pref = arrays[SETS[0]]
    full, pfull = arrays[SETS[1]]
    for column in ("subject_id", "stay_id", "hospital_id", "y_true"):
        if not ref[column].equals(full[column]):
            raise ValueError(f"Reference/full cohort mismatch: {task}/{model}/{seed}/{dataset}/{column}")
    return ref[["hospital_id", "y_true"]].copy(), pref, pfull


def contrast(y, ref, full):
    auc_r, brier_r = metrics(y, ref)
    auc_f, brier_f = metrics(y, full)
    return {"observation_gain": auc_f - auc_r,
            "brier_difference": brier_f - brier_r,
            "auroc_reference": auc_r, "auroc_full": auc_f,
            "brier_reference": brier_r, "brier_full": brier_f}


def binned(y, p, hospital_id):
    # Each hospital contributes a fraction of its own patients to every bin.
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    index = np.minimum(np.floor(p * 10).astype(int), 9)
    n = len(y)
    counts = np.bincount(index, minlength=10)
    pred_sums = np.bincount(index, weights=p, minlength=10)
    positives = np.bincount(index, weights=y, minlength=10)
    return [{"bin_index": i, "pred_weighted": pred_sums[i] / n,
             "obs_weighted": positives[i] / n, "weight": counts[i] / n,
             "hospital_id": hospital_id} for i in range(10)]


def recalculate(output_root: Path, maps: pd.DataFrame, eligibility: pd.DataFrame):
    maps = maps.set_index(["task", "model", "window_h", "seed", "predictor_set"])
    elig = eligibility[eligibility.window_h.eq(24) & eligibility.eligible.eq(True)]
    eligible_ids = {task: set(group.hospital_id.astype(str)) for task, group in elig.groupby("task")}
    internal_rows, external_rows, bin_rows = [], [], []
    for task in TASKS:
        for model in MODELS:
            for seed in SEEDS:
                base = {"task": task, "model": model, "window_h": 24, "seed": seed}
                for dataset in ("mimic_iv", "eicu"):
                    frame, pref, pfull = load_pair(output_root, maps, task, model, seed, dataset)
                    y = frame.y_true.to_numpy(dtype=int)
                    if dataset == "mimic_iv":
                        internal_rows.append({**base, **contrast(y, pref, pfull)})
                        continue
                    hids = frame.hospital_id.astype(str)
                    for hospital_id in sorted(eligible_ids[task]):
                        ix = np.flatnonzero(hids.eq(hospital_id).to_numpy())
                        if not len(ix):
                            raise ValueError(f"Missing eligible hospital: {task}/{hospital_id}")
                        yy, rr, ff = y[ix], pref[ix], pfull[ix]
                        row = contrast(yy, rr, ff)
                        if not np.isfinite(row["observation_gain"]):
                            raise ValueError(f"Eligible hospital is not evaluable: {task}/{hospital_id}")
                        external_rows.append({**base, "hospital_id": hospital_id, **row})
                        for predictor, probability in ((SETS[0], rr), (SETS[1], ff)):
                            for item in binned(yy, probability, hospital_id):
                                bin_rows.append({**base, "predictor_set": predictor, **item})
                print("probability", task, model, seed, flush=True)
    return pd.DataFrame(internal_rows), pd.DataFrame(external_rows), pd.DataFrame(bin_rows)
