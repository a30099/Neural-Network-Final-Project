"""依原始觀測與最終 Ridge v3 預測，繪製每日有效 OD 數量補值圖。"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from src.humob_data import iter_records
from visualize_predictions import configure_chinese_font, load_predictions


def count_pairs(od: dict[str, dict[str, float]]) -> int:
    """以原資料的稀疏 OD 定義計算當日列出的配對數。"""

    return sum(len(destinations) for destinations in od.values())


def main() -> None:
    parser = argparse.ArgumentParser(description="繪製每日有效 OD 數量補值圖")
    parser.add_argument("--dataset", type=Path, default=Path("humob2026-dataset.tsv"))
    parser.add_argument("--predictions", type=Path, default=Path("output/predictions_202402_202403_v3.tsv"))
    parser.add_argument("--output", type=Path, default=Path("output/figures/16_每日有效OD數量補值版.png"))
    args = parser.parse_args()
    configure_chinese_font()

    # 原始資料的 NA 日期不補入，與預測值分開保存，避免把補值當作觀測。
    observed = {record.date: count_pairs(record.od) for record in iter_records(args.dataset)
                if record.od is not None}
    predicted_rows = load_predictions(args.predictions)
    predicted = {date: count_pairs(od) for date, od in predicted_rows}
    if len(predicted) != len(predicted_rows):
        raise ValueError("預測檔含重複日期")
    excluded = {datetime(2024, 2, 2), datetime(2024, 3, 5)}
    expected = {datetime(2024, 2, 1) + timedelta(days=i) for i in range(60)} - excluded
    if set(predicted) != expected:
        raise ValueError("預測日期須為 2024 年 2～3 月指定的 58 日")
    if set(observed) & set(predicted):
        raise ValueError("觀測與預測日期重疊")

    start, end = min(observed), max(observed)
    dates = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    observed_values = [observed.get(date, np.nan) for date in dates]
    predicted_values = [predicted.get(date, np.nan) for date in dates]

    fig, ax = plt.subplots(figsize=(15, 5.5))
    ax.axvspan(datetime(2024, 2, 1), datetime(2024, 4, 1),
               color="#f0ad4e", alpha=0.12, label="2～3 月待補區間")
    ax.plot(dates, observed_values, color="#286090", linewidth=1.4,
            label="原始觀測（非 NA）")
    ax.plot(dates, predicted_values, color="#d05a32", linewidth=1.8,
            marker="o", markersize=2.6, label="Ridge v3 補值（58 日）")
    ax.axvline(datetime(2024, 1, 1), color="#c9302c", linestyle="--",
               linewidth=1.2, label="2024/01/01 地震")
    # 這兩日依作業規定不預測，圖上的折線在此斷開。
    for date in sorted(excluded):
        ax.axvline(date, color="#8b6b35", linestyle=":", linewidth=0.9, alpha=0.8)
    ax.set(title="每日有效 OD 數量：原始觀測與 2～3 月補值",
           xlabel="日期", ylabel="有效 OD pair 數量")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right", ncol=2)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)

    # 同時保留逐日數據，便於檢查圖中的觀測、補值與缺值來源。
    table = args.output.parent.parent / "tables" / "每日有效OD數量_觀測與補值.csv"
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["日期", "來源", "有效OD數量"])
        for date in dates:
            source = "觀測" if date in observed else "Ridge v3 補值" if date in predicted else "缺值"
            value = observed.get(date, predicted.get(date, ""))
            writer.writerow([date.strftime("%Y-%m-%d"), source, value])
    print(f"已輸出 {args.output}；觀測 {len(observed)} 日、補值 {len(predicted)} 日")


if __name__ == "__main__":
    main()
