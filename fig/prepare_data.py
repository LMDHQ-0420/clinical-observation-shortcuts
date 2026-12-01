#!/usr/bin/env python3
"""Prepare only the final, non-patient-level plotting data from frozen Exp1–Exp5."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.formal.statistics import compute_crgd

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "outputs"
TASKS = ["icu_mortality", "inhosp_mortality", "aki", "deterioration", "escalation"]
MODELS = ["lr", "rf", "xgb", "lgbm", "mlp"]
KEY = ["task", "model", "window_h", "seed"]
# Historical frozen columns are translated once, immediately after reading.
LEGACY_COLUMNS = (
    ("age_gap_observation_gain", "opg_age_gap"),
    ("age_gap_transfer_change", "opg_age_gap_change"),
    ("observation_gain_before", "opg_before"),
    ("observation_gain_after", "opg_after"),
    ("observation_gain_change", "state_opg_change"),
    ("observation_external_minus_internal", "transfer_opg_change"),
    ("treatment_external_minus_internal", "transfer_tpg_change"),
    ("combined_external_minus_internal", "transfer_cpg_change"),
    ("observation_transfer_change", "transfer_opg_change"),
    ("treatment_transfer_change", "transfer_tpg_change"),
    ("combined_transfer_change", "transfer_cpg_change"),
    ("reversal_fraction", "opg_reversal_rate"),
    ("internal_age_gap", "internal_opg_age_gap"),
    ("observation_gain", "opg"),
    ("treatment_gain", "tpg"),
    ("combined_gain", "cpg"),
)
SOURCE_FILES: dict[str, dict] = {}
PANEL_ROWS: dict[str, int] = {}


def read(exp: str, name: str) -> pd.DataFrame:
    path = OUT / exp / name
    result = pd.read_csv(path)
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    SOURCE_FILES[f"{exp}/{name}"] = {"rows": len(result), "sha256": digest}
    names = {column: next((column.replace(old, new) for old, new in LEGACY_COLUMNS
                           if old in column), column) for column in result.columns}
    if len(set(names.values())) != len(names):
        raise ValueError(f"Ambiguous frozen columns: {path}")
    return result.rename(columns=names)


def save(panel: str, data: pd.DataFrame) -> None:
    folder = ROOT / panel
    folder.mkdir(exist_ok=True)
    # One or more final, directly plotted tables per panel; no patient identifiers.
    forbidden = {"stay_id", "subject_id", "patient_id", "high_stay_id", "low_stay_id"}
    assert not (forbidden & set(data.columns)), panel
    data.to_csv(folder / "plot_data.csv.gz", index=False,
                compression={"method": "gzip", "mtime": 0})
    PANEL_ROWS[panel] = len(data)


def paired_age(age: pd.DataFrame) -> pd.DataFrame:
    age = age[age.environment.isin(["internal", "external_pooled"])
              & age.eligible.eq(True) & age.evaluable.eq(True)].copy()
    age = age.dropna(subset=["opg"])
    counts = age.groupby(KEY + ["age_group"]).environment.nunique().rename("n_env")
    age = age.join(counts, on=KEY + ["age_group"])
    return age[age.n_env.eq(2)].drop(columns="n_env")


def age_gap_common(contrast: pd.DataFrame) -> pd.DataFrame:
    d = contrast[contrast.environment.isin(["internal", "external_pooled"])].copy()
    d = d.dropna(subset=["opg_age_gap"])
    count = d.groupby(KEY).environment.nunique().rename("n_env")
    d = d.join(count, on=KEY)
    return d[d.n_env.eq(2)].drop(columns="n_env")


def probability() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    from analysis.probability import recalculate

    maps = read("exp5", "calibration_maps.csv.gz")
    assert len(maps) == 250
    assert not maps.duplicated(KEY + ["predictor_set"]).any()
    assert set(maps.task) == set(TASKS) and set(maps.model) == set(MODELS)
    eligibility = read("exp5", "hospital_eligibility.csv")
    internal, external, bins = recalculate(OUT, maps, eligibility)
    assert len(internal) == 125 and internal[KEY].duplicated().sum() == 0
    assert external[KEY + ["hospital_id"]].duplicated().sum() == 0
    formal = read("exp5", "probability_contrasts.csv.gz")
    formal = formal[(formal.variant == "source_calibrated") & (formal.window_h == 24)
                    & formal.evaluable.eq(True)].copy()
    fi = formal[(formal.dataset == "mimic_iv") & (formal.scope == "pooled")]
    fe = formal[(formal.dataset == "eicu") & (formal.scope == "hospital")
                & formal.eligible_hospital_full.eq(True)
                & formal.eligible_hospital_reference.eq(True)].copy()
    fe["hospital_id"] = fe.hospital_id.astype("Int64").astype(str)
    for fresh, previous, keys in [(internal, fi, KEY),
                                  (external, fe, KEY + ["hospital_id"])]:
        compare = fresh.merge(previous[keys + ["opg", "brier_difference"]],
                              on=keys, suffixes=("_new", "_formal"), validate="one_to_one")
        assert len(compare) == len(fresh) == len(previous)
        for metric in ("opg", "brier_difference"):
            assert np.allclose(compare[metric + "_new"], compare[metric + "_formal"],
                               atol=1e-11)
    return internal, external, bins


def common_hospitals(external: pd.DataFrame, sensitivity: bool = False) -> pd.DataFrame:
    e = external.copy()
    if sensitivity:
        elig = read("exp5", "hospital_eligibility.csv")
        ids = elig[elig.sensitivity_eligible.eq(True)][["task", "hospital_id"]].drop_duplicates()
        ids["hospital_id"] = ids.hospital_id.astype("Int64").astype(str)
        e = e.merge(ids, on=["task", "hospital_id"], validate="many_to_one")
    complete = e.groupby(["task", "hospital_id"]).agg(
        n_models=("model", "nunique"), n_rows=("seed", "size"))
    valid = complete[(complete.n_models == 5) & (complete.n_rows == 25)].index
    return e.set_index(["task", "hospital_id"]).loc[valid].reset_index()


def bootstrap_xy(g: pd.DataFrame, seed: int = 20261130, n: int = 5000) -> dict:
    h = g.groupby("hospital_id", as_index=False)[["opg", "brier_difference"]].mean()
    x, y = h.opg.to_numpy(float), h.brier_difference.to_numpy(float)
    assert len(x) > 1 and np.isfinite(x).all() and np.isfinite(y).all()
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(h), size=(n, len(h)))
    xb, yb = x[draw].mean(axis=1), y[draw].mean(axis=1)
    return {"opg": x.mean(), "opg_low": np.quantile(xb, .025),
            "opg_high": np.quantile(xb, .975),
            "brier_difference": y.mean(), "brier_difference_low": np.quantile(yb, .025),
            "brier_difference_high": np.quantile(yb, .975), "n_hospitals": len(h),
            "bootstrap_seed": seed, "bootstrap_draws": n}


def prepare() -> None:
    m = read("exp1", "model_metrics.csv.gz")
    g = read("exp1", "gain_metrics.csv.gz")
    assert m["evaluable"].all() and len(m) == 2500
    save("fig1b", m[[*KEY, "predictor_set", "auroc"]])
    au = m.pivot(index=KEY, columns="predictor_set", values="auroc").reset_index()
    au = au.join(pd.DataFrame.from_records(au.apply(
        lambda row: compute_crgd(row.clinical_state, row.clinical_state_treatment,
                                 row.full_model), axis=1)))
    assert len(au) == 625
    check = au[KEY + ["opg", "tpg", "cpg"]].merge(
        g[KEY + ["opg", "tpg", "cpg"]],
        on=KEY, suffixes=("_new", "_formal"), validate="one_to_one")
    for metric in ("opg", "tpg", "cpg"):
        assert np.allclose(check[metric + "_new"], check[metric + "_formal"], atol=1e-12)
    save("fig1c", au[[*KEY, "opg"]])

    b = read("exp2", "matched_task_balance.csv.gz")
    bc = read("exp2", "matched_task_balance_covariates.csv.gz")
    assert len(b) == 125 and int(b.balance_pass.sum()) == 107
    bc = bc[bc.stage.isin(["before", "final"])].copy()
    bc["absolute_smd"] = bc.smd.abs()
    s = bc.groupby(["covariate", "stage"], as_index=False).absolute_smd.agg(
        ["count", "median", "min", "max"]).reset_index()
    s["balance_groups_total"] = 125
    s["balance_groups_pass"] = 107
    save("fig2a", s)
    mc = read("exp2", "matched_contrasts.csv.gz")
    valid = mc[mc.balance_pass.eq(True) & mc.opg.notna()].copy()
    assert len(valid) == 535
    mm = read("exp2", "matched_metrics.csv.gz")
    ma = mm.pivot(index=KEY, columns="predictor_set", values="auroc").reset_index()
    ma = ma.join(pd.DataFrame.from_records(ma.apply(
        lambda row: compute_crgd(row.clinical_state, row.clinical_state_treatment,
                                 row.full_model), axis=1)))
    valid = valid.drop(columns=["opg", "cpg"]).merge(
        ma[[*KEY, "opg", "cpg"]], on=KEY, validate="one_to_one")
    formal = mc[mc.balance_pass.eq(True) & mc.opg.notna()].merge(
        valid[[*KEY, "opg", "cpg"]], on=KEY,
        suffixes=("_formal", "_new"), validate="one_to_one")
    for metric in ("opg", "cpg"):
        assert np.allclose(formal[metric + "_formal"], formal[metric + "_new"], atol=1e-12)
    save("fig2b", valid[[*KEY, "cpg", "opg"]])
    paired = au[[*KEY, "opg"]].rename(columns={"opg": "original_gain"})
    paired = paired.merge(valid[[*KEY, "opg"]].rename(
        columns={"opg": "matched_gain"}), on=KEY, validate="one_to_one")
    assert len(paired) == 535
    save("fig2c", paired)
    sc = read("exp2", "state_control_contrasts.csv.gz")
    assert len(sc) == 125 and sc.evaluable.all()
    state = read("exp2", "state_control_metrics.csv.gz")
    state = state[state.evaluable.eq(True)]
    state_au = state.pivot(index=KEY + ["state_representation"],
                           columns="predictor_set", values="auroc").reset_index()
    state_au["opg"] = state_au.apply(
        lambda row: compute_crgd(np.nan, row.clinical_state_treatment,
                                 row.full_model)["opg"], axis=1)
    state_gain = state_au.pivot(index=KEY, columns="state_representation",
                                values="opg").reset_index().rename(columns={
        "first_measurements": "opg_before",
        "first_plus_latest": "opg_after"})
    assert len(state_gain) == 125
    compare = state_gain.merge(sc[KEY + ["opg_before", "opg_after"]],
                               on=KEY, suffixes=("_new", "_formal"), validate="one_to_one")
    for metric in ("opg_before", "opg_after"):
        assert np.allclose(compare[metric + "_new"], compare[metric + "_formal"], atol=1e-12)
    save("fig2d", state_gain)
    save("s3", state[[*KEY, "state_representation", "predictor_set", "auroc"]])
    context = read("exp2", "context_metrics.csv.gz")
    save("s1", context[context.evaluable.eq(True)][[*KEY, "admission_source", "opg"]])
    diagnosis = read("exp2", "diagnosis_metrics.csv.gz")
    save("s2", diagnosis[diagnosis.evaluable.eq(True)][[*KEY, "diagnosis_stratum", "opg"]])

    gc = read("exp3", "gain_components.csv.gz")
    compare = au[KEY + ["cpg", "opg", "tpg"]].merge(
        gc[KEY + ["cpg", "opg", "tpg"]],
        on=KEY, suffixes=("_new", "_formal"), validate="one_to_one")
    for metric in ("cpg", "opg", "tpg"):
        assert np.allclose(compare[metric + "_new"], compare[metric + "_formal"], atol=1e-12)
    save("fig3a", au[[*KEY, "cpg", "opg"]])
    save("fig3b", au[[*KEY, "tpg"]])
    tr = read("exp3", "transfer_components.csv.gz")
    tr = tr[tr.eligible.eq(True) & tr.evaluable.eq(True)].dropna(
        subset=["transfer_opg_change"])
    change = tr.opg_external - tr.opg_internal
    assert np.allclose(change, tr.transfer_opg_change, atol=1e-12)
    tr["transfer_opg_change"] = change
    transfer = tr.groupby(KEY, as_index=False).agg(
        transfer_opg_change=("transfer_opg_change", "mean"),
        n_hospitals=("hospital_id", "nunique"))
    assert len(transfer) == 625
    save("fig3c", transfer)

    am = read("exp4", "age_metrics.csv.gz")
    diff = am.apply(lambda row: compute_crgd(np.nan, row.auroc_clinical_state_treatment,
                                              row.auroc_full_model)["opg"], axis=1)
    mask = diff.notna() & am.opg.notna()
    assert np.allclose(diff[mask], am.loc[mask, "opg"], atol=1e-12)
    am["opg"] = diff
    age = paired_age(am)
    save("fig4a", age[[*KEY, "environment", "age_group", "opg"]])
    ac = read("exp4", "age_contrasts.csv.gz")
    gaps = age_gap_common(ac)
    save("fig4b", gaps[[*KEY, "environment", "opg_age_gap"]])
    at = read("exp4", "age_transfer_contrasts.csv.gz")
    gap_change = at.opg_age_gap - at.internal_opg_age_gap
    mask = gap_change.notna() & at.opg_age_gap_change.notna()
    assert np.allclose(gap_change[mask], at.loc[mask, "opg_age_gap_change"], atol=1e-12)
    at["opg_age_gap_change"] = gap_change
    atp = at[(at.environment == "external_pooled") & at.opg_age_gap_change.notna()]
    assert len(atp) == 625
    save("fig4c", atp[[*KEY, "opg_age_gap_change"]])
    ath = at[(at.environment == "external_hospital") & at.opg_age_gap_change.notna()]
    save("s7", ath[[*KEY, "hospital_id", "opg_age_gap_change"]])

    internal, external, raw_bins = probability()
    ext_config = external.groupby(KEY, as_index=False).agg(
        brier_difference=("brier_difference", "mean"),
        n_hospitals=("hospital_id", "nunique"))
    assert len(ext_config) == 125
    ins = internal[[*KEY, "brier_difference"]].assign(environment="internal")
    exs = ext_config[[*KEY, "brier_difference"]].assign(environment="external")
    save("fig5a", pd.concat([ins, exs], ignore_index=True))
    common = common_hospitals(external)
    hospital_model = common.groupby(["task", "hospital_id", "model"], as_index=False).agg(
        opg=("opg", "mean"),
        brier_difference=("brier_difference", "mean"), n_seeds=("seed", "nunique"))
    assert hospital_model.n_seeds.eq(5).all()
    save("fig5b", hospital_model)
    points = []
    for (task, model), sub in common.groupby(["task", "model"]):
        points.append({"task": task, "model": model, **bootstrap_xy(sub)})
    points = pd.DataFrame(points)
    assert len(points) == 25
    save("fig5c", points)

    reversal = read("exp5", "hospital_reversal.csv.gz")
    save("s4", reversal[["task", "hospital_id", "opg_reversal_rate", "n_configs"]])
    ids = common[["task", "hospital_id"]].drop_duplicates()
    bins = raw_bins.merge(ids, on=["task", "hospital_id"], validate="many_to_one")
    curves = bins.groupby(["task", "model", "seed", "predictor_set", "bin_index"],
                          as_index=False).agg(pred_sum=("pred_weighted", "sum"),
                                              obs_sum=("obs_weighted", "sum"),
                                              weight=("weight", "sum"))
    curves["predicted_risk"] = curves.pred_sum / curves.weight
    curves["observed_risk"] = curves.obs_sum / curves.weight
    center = curves.groupby(["task", "model", "predictor_set", "bin_index"],
                            as_index=False).agg(predicted_risk=("predicted_risk", "mean"),
                                                observed_risk=("observed_risk", "mean"),
                                                n_seeds=("seed", "nunique"))
    save("s5", center)
    sensitive = common_hospitals(external, sensitivity=True)
    s6 = sensitive.groupby(["task", "model", "hospital_id"], as_index=False).agg(
        brier_difference=("brier_difference", "mean"), n_seeds=("seed", "nunique"))
    save("s6", s6)

    (ROOT / "source_manifest.json").write_text(json.dumps({
        "sources": SOURCE_FILES, "panel_rows": PANEL_ROWS,
        "scope": "Frozen formal Exp1–Exp5 and restricted frozen predictions; no patient-level data exported",
        "restricted_prediction_pattern": "outputs/calibration/<task>/24h/<model>/seed<seed>/<predictor>_<dataset>_predictions.csv.gz",
        "seeds": [42, 43, 44, 45, 46], "tasks": TASKS, "models": MODELS,
    }, indent=2), encoding="utf-8")
    print(json.dumps(PANEL_ROWS, indent=2))


if __name__ == "__main__":
    prepare()
