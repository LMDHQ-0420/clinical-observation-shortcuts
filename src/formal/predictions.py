"""按显式字段类型读取患者概率，避免 CSV 自动推断混淆身份和数值列。"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def read_prediction_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"dataset", "subject_id", "stay_id", "hospital_id", "age", "window_h",
                "seed", "y_true", "probability", "fit_id", "prediction_id", "evaluation_id"}
    if not required.issubset(frame.columns):
        raise ValueError(f"患者预测缺少字段: {path}")
    for column in ("stay_id", "window_h", "seed", "y_true"):
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype("int64")
    for column in ("hospital_id", "age", "probability"):
        frame[column] = pd.to_numeric(frame[column].where(frame[column].ne(""), np.nan), errors="raise")
    if frame.dataset.eq("mimic_iv").all():
        frame["subject_id"] = pd.to_numeric(frame.subject_id, errors="raise").astype("int64")
    return frame
