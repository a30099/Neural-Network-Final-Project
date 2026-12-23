"""HuMob 2026 資料讀取與特徵工程工具。

資料集每一列包含日期與一個 Python 巢狀字典。為避免把 49 MB 的原始文字
一次複製多份，本模組採逐列解析，並在解析當下計算每日特徵。
"""

from __future__ import annotations

import ast
import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator

import numpy as np


UNKNOWN_GRID = "-1_-1"
EARTHQUAKE_DATE = datetime(2024, 1, 1)


@dataclass
class DailyRecord:
    """單日 OD 資料；od 為 origin -> destination -> 人流量。"""

    date: datetime
    od: dict[str, dict[str, float]] | None

    @property
    def is_na(self) -> bool:
        return self.od is None


def parse_grid(grid_id: str) -> tuple[int, int]:
    """將 README 定義的 ``y_x`` 格網編號轉成 ``(y, x)``。"""

    y_text, x_text = grid_id.split("_")
    return int(y_text), int(x_text)


def iter_records(dataset_path: str | Path) -> Iterator[DailyRecord]:
    """逐日讀取 TSV；資料中的 NA 會轉成 ``None``。"""

    with Path(dataset_path).open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                date_text, raw = line.rstrip("\n").split("\t", 1)
            except ValueError as exc:
                raise ValueError(f"第 {line_number} 列不是兩欄 TSV") from exc

            date = datetime.strptime(date_text, "%Y%m%d")
            if raw == "NA":
                yield DailyRecord(date=date, od=None)
            else:
                parsed = ast.literal_eval(raw)
                yield DailyRecord(date=date, od=parsed)


BASELINE_FEATURES = [
    "OD數量",
    "起點格網數",
    "終點格網數",
    "平均OD人流",
    "最大OD人流",
]

IMPROVED_FEATURES = BASELINE_FEATURES + [
    "未知區域流量比例",
    "同格移動比例",
    "短距離比例",
    "中距離比例",
    "長距離比例",
    "加權平均距離_km",
    "OD熵",
    "前10大OD占比",
    "評分框內流量比例",
]


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0 else 0.0


def extract_daily_features(record: DailyRecord) -> dict[str, float | str]:
    """把單日稀疏 OD matrix 轉成可解釋的每日統計特徵。"""

    if record.od is None:
        raise ValueError("NA 日期不能計算每日特徵")

    values: list[float] = []
    destinations: set[str] = set()
    total_flow = 0.0
    unknown_flow = 0.0
    same_grid_flow = 0.0
    short_flow = 0.0
    medium_flow = 0.0
    long_flow = 0.0
    bbox_flow = 0.0
    weighted_distance = 0.0
    spatial_flow = 0.0

    for origin, destination_map in record.od.items():
        oy, ox = parse_grid(origin)
        for destination, raw_value in destination_map.items():
            value = float(raw_value)
            dy, dx = parse_grid(destination)
            values.append(value)
            destinations.add(destination)
            total_flow += value

            # -1_-1 為資料中未寫入 README 的未知／區域外格網，不能拿來算距離。
            if origin == UNKNOWN_GRID or destination == UNKNOWN_GRID:
                unknown_flow += value
                continue

            if origin == destination:
                same_grid_flow += value

            # 每一格約 2 km，以格網中心的歐氏距離近似移動距離。
            distance_km = math.hypot(dx - ox, dy - oy) * 2.0
            weighted_distance += distance_km * value
            spatial_flow += value

            if distance_km <= 4.0:
                short_flow += value
            elif distance_km <= 10.0:
                medium_flow += value
            else:
                long_flow += value

            # README 的 30~70、35~70 實際上是 x/y 格網索引。
            origin_in_box = 30 <= ox <= 70 and 35 <= oy <= 70
            destination_in_box = 30 <= dx <= 70 and 35 <= dy <= 70
            if origin_in_box and destination_in_box:
                bbox_flow += value

    value_array = np.asarray(values, dtype=np.float64)
    if value_array.size == 0:
        raise ValueError(f"{record.date:%Y-%m-%d} 沒有任何 OD pair")

    probabilities = value_array / value_array.sum()
    entropy = float(-(probabilities * np.log(probabilities + 1e-12)).sum())
    top_n = min(10, value_array.size)
    top10_flow = float(np.partition(value_array, -top_n)[-top_n:].sum())

    if record.date < EARTHQUAKE_DATE:
        period = "地震前"
    else:
        period = "地震後"

    return {
        "日期": record.date.strftime("%Y-%m-%d"),
        "時期": period,
        "總人流量": total_flow,
        "OD數量": float(value_array.size),
        "起點格網數": float(len(record.od)),
        "終點格網數": float(len(destinations)),
        "平均OD人流": float(value_array.mean()),
        "最大OD人流": float(value_array.max()),
        "未知區域流量比例": _safe_ratio(unknown_flow, total_flow),
        "同格移動比例": _safe_ratio(same_grid_flow, total_flow),
        "短距離比例": _safe_ratio(short_flow, spatial_flow),
        "中距離比例": _safe_ratio(medium_flow, spatial_flow),
        "長距離比例": _safe_ratio(long_flow, spatial_flow),
        "加權平均距離_km": _safe_ratio(weighted_distance, spatial_flow),
        "OD熵": entropy,
        "前10大OD占比": _safe_ratio(top10_flow, total_flow),
        "評分框內流量比例": _safe_ratio(bbox_flow, total_flow),
    }


def build_daily_feature_table(dataset_path: str | Path) -> list[dict[str, float | str]]:
    """計算所有非 NA 日期的每日特徵表。"""

    rows: list[dict[str, float | str]] = []
    for record in iter_records(dataset_path):
        if not record.is_na:
            rows.append(extract_daily_features(record))
    return rows


def write_feature_csv(rows: list[dict[str, float | str]], output_path: str | Path) -> None:
    """使用 UTF-8 BOM 輸出，讓 Windows Excel 可直接正確顯示繁體中文。"""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def period_outflow_heatmaps(dataset_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """計算 2023/12（震前）與 2024/01（震後）的平均每日起點人流熱圖。"""

    sums = {
        "pre": np.zeros((70, 100), dtype=np.float64),
        "post": np.zeros((70, 100), dtype=np.float64),
    }
    day_counts = defaultdict(int)

    for record in iter_records(dataset_path):
        if record.od is None:
            continue
        month = record.date.strftime("%Y-%m")
        key = "pre" if month == "2023-12" else "post" if month == "2024-01" else None
        if key is None:
            continue
        day_counts[key] += 1
        for origin, destinations in record.od.items():
            if origin == UNKNOWN_GRID:
                continue
            y, x = parse_grid(origin)
            sums[key][y - 1, x - 1] += sum(float(v) for v in destinations.values())

    return sums["pre"] / day_counts["pre"], sums["post"] / day_counts["post"]


def date_features(date: datetime, origin: datetime) -> np.ndarray:
    """建立 OD 補值模型使用的日期特徵，不直接使用月份類別避免硬切月份。"""

    days = (date - origin).days
    day_of_year = date.timetuple().tm_yday
    features = [
        days / 365.0,
        math.sin(2 * math.pi * day_of_year / 366.0),
        math.cos(2 * math.pi * day_of_year / 366.0),
        math.sin(2 * math.pi * date.weekday() / 7.0),
        math.cos(2 * math.pi * date.weekday() / 7.0),
        float(date.weekday() >= 5),
        float(date >= EARTHQUAKE_DATE),
    ]
    return np.asarray(features, dtype=np.float32)

