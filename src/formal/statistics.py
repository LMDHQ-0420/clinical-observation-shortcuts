"""同患者概率的可复算指标与同步重采样。"""
from __future__ import annotations
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata


def assess(y: np.ndarray, probability: np.ndarray) -> dict:
    y = np.asarray(y)
    p = np.asarray(probability, dtype=float)
    if len(y) != len(p) or not np.isfinite(p).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("标签或概率不完整")
    n_pos = int(y.sum())
    out = {"n": len(y), "n_positive": n_pos, "n_negative": len(y) - n_pos,
           "brier": float(np.mean((p - y) ** 2)) if len(y) else np.nan}
    if len(y) == 0 or n_pos == 0 or n_pos == len(y):
        return {**out, "auroc": np.nan, "evaluable": False,
                "unevaluable_reason": "empty" if not len(y) else "single_class"}
    ranks = rankdata(p, method="average")
    auroc = float((ranks[y.astype(bool)].sum() - n_pos * (n_pos + 1) / 2) /
                  (n_pos * (len(y) - n_pos)))
    return {**out, "auroc": auroc, "evaluable": True,
            "unevaluable_reason": ""}


def compute_crgd(auroc_state: float, auroc_treatment: float,
                 auroc_full: float) -> dict[str, float]:
    """Signed AUROC increments for a fixed state → treatment → full input order."""
    state, treatment, full = map(float, (auroc_state, auroc_treatment, auroc_full))
    result = {"cpg": full - state, "tpg": treatment - state,
              "opg": full - treatment}
    if all(np.isfinite(value) for value in result.values()):
        if abs(result["cpg"] - result["tpg"] - result["opg"]) > 1e-12:
            raise ValueError("CRGD identity failed")
    return result


def crgd_metrics(metrics: dict[str, dict]) -> dict[str, float]:
    """Evaluate aligned predictor sets; Brier remains an independent contrast."""
    state = metrics["clinical_state"]["auroc"] if "clinical_state" in metrics else np.nan
    reference = metrics["clinical_state_treatment"]
    full = metrics["full_model"]
    return {**compute_crgd(state, reference["auroc"], full["auroc"]),
            "brier_difference": full["brier"] - reference["brier"]}


def paired_interval(y: np.ndarray, probabilities: dict[str, np.ndarray],
                    n_bootstrap: int, identity: str, pair_id: np.ndarray | None = None) -> dict:
    """同一抽样索引同时作用于所有模型；匹配分析可按 pair_id 成对抽样。"""
    seed = int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=int)
    unique_ids = np.arange(len(y)) if pair_id is None else np.unique(pair_id)
    pair_rows = None
    pair_groups = None
    if pair_id is not None:
        pair_id = np.asarray(pair_id)
        if len(pair_id) != len(y):
            raise ValueError("匹配对 ID 与患者数量不一致")
        positions = np.searchsorted(unique_ids, pair_id)
        counts = np.bincount(positions, minlength=len(unique_ids))
        ordered_rows = np.argsort(positions, kind="stable")
        if len(counts) and np.all(counts == counts[0]):
            pair_rows = ordered_rows.reshape(len(unique_ids), int(counts[0]))
        else:
            pair_groups = np.split(ordered_rows, np.cumsum(counts)[:-1])
    arrays = {name: np.asarray(p, dtype=float) for name, p in probabilities.items()}
    if not np.isin(y, [0, 1]).all() or any(len(p) != len(y) or not np.isfinite(p).all()
                                            for p in arrays.values()):
        raise ValueError("标签或概率不完整")
    values = {"opg": [], "tpg": [], "cpg": [],
              "brier_difference": []}
    for _ in range(n_bootstrap):
        draw = rng.choice(unique_ids, len(unique_ids), replace=True)
        if pair_id is None:
            ix = draw
        elif pair_rows is not None:
            ix = pair_rows[np.searchsorted(unique_ids, draw)].ravel()
        else:
            ix = np.concatenate([pair_groups[position] for position in np.searchsorted(unique_ids, draw)])
        yy = y[ix]
        n_pos = int(yy.sum())
        n_neg = len(yy) - n_pos
        if not n_pos or not n_neg:
            continue
        positive = yy.astype(bool)
        current = {}
        for name, p in arrays.items():
            score = p[ix]
            ranks = rankdata(score, method="average")
            auroc = float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
            current[name] = {"auroc": auroc, "brier": float(np.mean((score - yy) ** 2))}
        for name, value in crgd_metrics(current).items():
            values[name].append(value)
    result = {"bootstrap_unit": "matched_pair" if pair_id is not None else "patient",
              "bootstrap_seed": seed, "bootstrap_requested": n_bootstrap,
              "bootstrap_valid": len(values["opg"])}
    for name, sample in values.items():
        result[f"{name}_ci_low"] = float(np.quantile(sample, .025)) if sample else np.nan
        result[f"{name}_ci_high"] = float(np.quantile(sample, .975)) if sample else np.nan
    return result


def seed_synchronous_probability_interval(y: np.ndarray, reference: np.ndarray,
                                          full: np.ndarray, n_bootstrap: int,
                                          identity: str) -> dict:
    """按患者同步重采样；五个种子分别算指标后再平均差值。"""
    y = np.asarray(y, dtype=int)
    reference = np.asarray(reference, dtype=float)
    full = np.asarray(full, dtype=float)
    if reference.shape != full.shape or reference.ndim != 2 or reference.shape[1] != len(y):
        raise ValueError('种子概率与患者维度不一致')
    seed = int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], 'big')
    rng = np.random.default_rng(seed)
    values = {'opg': [], 'brier_difference': []}
    for _ in range(n_bootstrap):
        ix = rng.integers(0, len(y), len(y))
        yy = y[ix]
        if len(np.unique(yy)) < 2:
            continue
        gains_by_seed, brier_by_seed = [], []
        for j in range(reference.shape[0]):
            a = assess(yy, reference[j, ix])
            b = assess(yy, full[j, ix])
            gains_by_seed.append(compute_crgd(np.nan, a['auroc'], b['auroc'])['opg'])
            brier_by_seed.append(b['brier'] - a['brier'])
        values['opg'].append(float(np.mean(gains_by_seed)))
        values['brier_difference'].append(float(np.mean(brier_by_seed)))
    result = {'bootstrap_unit': 'patient_shared_across_seeds_and_models',
              'bootstrap_seed': seed, 'bootstrap_requested': n_bootstrap,
              'bootstrap_valid': len(values['opg'])}
    for key, sample in values.items():
        result[f'{key}_ci_low'] = float(np.quantile(sample, .025)) if sample else np.nan
        result[f'{key}_ci_high'] = float(np.quantile(sample, .975)) if sample else np.nan
    return result
