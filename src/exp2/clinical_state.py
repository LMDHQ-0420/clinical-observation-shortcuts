"""从截点前生命体征事件提取最后可用值及精确测量、可用时间。"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from src.data.semantic_events import mimic_vital_events
from src.formal.identity import file_hash

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
WINDOWS = (3, 6, 12, 18, 24)
VITAL_IDS = {
    "hr": (220045,), "sbp": (220179, 220050),
    "dbp": (220180, 220051), "temp": (223761, 223762, 226329),
    "rr": (220210, 224690), "spo2": (220277,),
}
ID_TO_NAME = {item: name for name, ids in VITAL_IDS.items() for item in ids}


def extract_one(arg: tuple[int, pd.Timestamp, Path]) -> list[dict]:
    stay_id, intime, cache_root = arg
    path = cache_root / f'{stay_id}.parquet'
    if path.exists():
        events = pd.read_parquet(path, columns=['itemid','charttime','storetime','valuenum'])
        events['charttime']=pd.to_datetime(events.charttime,errors='coerce',format='mixed')
        events['storetime']=pd.to_datetime(events.storetime,errors='coerce',format='mixed')
        events['available_time']=events[['charttime','storetime']].max(axis=1).where(events.storetime.notna())
        events=mimic_vital_events(events)
        events=events.loc[events.measurement_time.ge(intime) &
            events.available_time.lt(intime+pd.Timedelta(hours=24))]
    else:
        events=pd.DataFrame(columns=['concept','measurement_time','available_time','value','priority'])
    rows=[]
    for window in WINDOWS:
        cutoff=intime+pd.Timedelta(hours=window)
        subset=events.loc[events.available_time.lt(cutoff)].sort_values(
            ['measurement_time','concept','priority','available_time']).drop_duplicates(
            ['concept','measurement_time']).sort_values(['available_time','measurement_time'])
        row={'stay_id':int(stay_id),'window_h':window,'prediction_cutoff':cutoff}
        for name in VITAL_IDS:
            part=subset.loc[subset.concept.eq(name)]
            seen=bool(len(part))
            row[name+'_observed']=seen
            row[name+'_value']=float(part.value.iloc[-1]) if seen else np.nan
            row[name+'_charttime']=pd.Timestamp(part.measurement_time.iloc[-1]) if seen else pd.NaT
            row[name+'_available_time']=pd.Timestamp(part.available_time.iloc[-1]) if seen else pd.NaT
        rows.append(row)
    return rows


def build(data_root: Path) -> None:
    cohort = pd.read_parquet(data_root / "mimic_iv_3h.parquet", columns=["stay_id"])
    stays = pd.read_csv(
        ROOT / "data/raw/mimic_iv/mimic-iv-2.2/icu/icustays.csv.gz",
        usecols=["stay_id", "intime"],
    )
    stays.intime = pd.to_datetime(stays.intime, errors="coerce", format="mixed")
    frame = cohort.merge(stays, on="stay_id", validate="one_to_one")
    if frame.intime.isna().any():
        raise ValueError("ICU 入科时间缺失")
    eligible = {window: set(pd.read_parquet(data_root / f'mimic_iv_{window}h.parquet',
                                             columns=['stay_id']).stay_id)
                for window in WINDOWS}
    out = data_root / "mimic_iv_clinical_state.parquet"
    temp = out.with_suffix(".tmp.parquet")
    writer = None
    cache_root=data_root/'cache_mimic/chartevents'
    inputs = [(int(stay_id),intime,cache_root) for stay_id,intime in
              frame[["stay_id", "intime"]].itertuples(index=False, name=None)]
    with ProcessPoolExecutor(max_workers=16) as pool:
        batch = []
        for i, rows in enumerate(pool.map(extract_one, inputs, chunksize=16), 1):
            batch.extend(row for row in rows if row['stay_id'] in eligible[row['window_h']])
            if i % 1000 == 0 or i == len(inputs):
                table = pa.Table.from_pandas(pd.DataFrame(batch), preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(temp, table.schema, compression="zstd")
                writer.write_table(table)
                batch.clear()
                if i % 5000 == 0:
                    print("stays processed", i, flush=True)
    if writer is None:
        raise ValueError("没有生命体征数据")
    writer.close()
    temp.replace(out)
    result = pd.read_parquet(out)
    if len(result) != sum(len(stays) for stays in eligible.values()):
        raise ValueError("提取结果行数不符")
    report = {
        "source": str(cache_root),
        "source_event_time": "charttime",
        "availability_time": "max(charttime,storetime)",
        "selection": "[ICU intime, prediction cutoff); latest availability time, then latest charttime",
        "rows": len(result),
        "sha256": file_hash(out),
        "source_cache_manifest_sha256": file_hash(cache_root / "manifest.json"),
        "cohort_sha256": {str(window): file_hash(data_root / f"mimic_iv_{window}h.parquet") for window in WINDOWS},
        "coverage": result.groupby("window_h")[[v + "_observed" for v in VITAL_IDS]].mean().to_dict("index"),
    }
    (data_root / "mimic_iv_clinical_state_manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print("complete", len(result), out, flush=True)
