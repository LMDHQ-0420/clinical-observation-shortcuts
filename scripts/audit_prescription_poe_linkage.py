"""核查 3 h 正式风险集对应住院的处方与 POE 医嘱时间关联。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--data-root", type=Path, default=Path("data/processed/landmark_v2_staging"))
    parser.add_argument("--poe-times", type=Path, default=Path("data/processed/poe_order_times.parquet"))
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/.landmark_v2_staging/prescription_poe_linkage_audit.json"))
    args = parser.parse_args()
    raw = Path(yaml.safe_load(args.config.read_text())["data"]["mimic_iv_dir"])
    stays = set(pd.read_parquet(args.data_root / "mimic_iv_3h.parquet", columns=["hadm_id"]).hadm_id)
    known_poe = set(pd.read_parquet(args.poe_times, columns=["poe_id"]).poe_id.astype(str))
    counts = {"prescription_rows_for_3h_riskset": 0, "nonmissing_poe_id": 0,
              "poe_id_with_order_time": 0, "poe_id_without_order_time": 0,
              "missing_poe_id": 0}
    for chunk in pd.read_csv(raw / "hosp/prescriptions.csv.gz", usecols=["hadm_id", "poe_id"],
                             chunksize=250_000, low_memory=False):
        selected = chunk.loc[chunk.hadm_id.isin(stays)]
        ids = selected.poe_id.dropna().astype(str)
        linked = sum(1 for poe_id in ids if poe_id in known_poe)
        counts["prescription_rows_for_3h_riskset"] += len(selected)
        counts["nonmissing_poe_id"] += len(ids)
        counts["poe_id_with_order_time"] += linked
        counts["poe_id_without_order_time"] += len(ids) - linked
        counts["missing_poe_id"] += int(selected.poe_id.isna().sum())
    total = counts["prescription_rows_for_3h_riskset"]
    if total != counts["poe_id_with_order_time"] + counts["poe_id_without_order_time"] + counts["missing_poe_id"]:
        raise ValueError("处方 POE 关联分组未覆盖全部记录")
    result = {"population": "all prescription rows of hospital admissions in the 3h risk set",
              "denominator": "prescription rows, not pre-landmark orders", **counts,
              "linked_fraction": counts["poe_id_with_order_time"] / total}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(args.output)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
