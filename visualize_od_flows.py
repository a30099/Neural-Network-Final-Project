"""將 58 天補值轉成保留起點、終點與時間變化的 OD 人流圖。"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from src.humob_data import iter_records, parse_grid
from visualize_predictions import configure_chinese_font, load_predictions


def in_box(grid: str) -> bool:
    """以格網編號判斷是否在作業評分框內。"""

    y, x = parse_grid(grid)
    return 30 <= x <= 70 and 35 <= y <= 70


def pair_value(od: dict[str, dict[str, float]], pair: tuple[str, str]) -> float:
    """取指定有方向 OD 配對的人流；稀疏資料未列出時視為零。"""

    return float(od.get(pair[0], {}).get(pair[1], 0.0))


def main() -> None:
    parser = argparse.ArgumentParser(description="視覺化有方向 OD 人流與逐日變化")
    parser.add_argument("--dataset", type=Path, default=Path("humob2026-dataset.tsv"))
    parser.add_argument("--predictions", type=Path,
                        default=Path("output/predictions_202402_202403_v3.tsv"))
    parser.add_argument("--output", type=Path, default=Path("output/figures"))
    args = parser.parse_args()
    configure_chinese_font()
    args.output.mkdir(parents=True, exist_ok=True)

    predicted = dict(load_predictions(args.predictions))
    observed = {r.date: r.od for r in iter_records(args.dataset)
                if r.od is not None and datetime(2024, 1, 1) <= r.date <= datetime(2024, 4, 30)}
    feb = {day: od for day, od in predicted.items() if day.month == 2}
    mar = {day: od for day, od in predicted.items() if day.month == 3}

    # 先按 58 天日平均挑出評分框內主要「跨格網、有方向」OD 配對。
    totals: dict[tuple[str, str], float] = defaultdict(float)
    for od in predicted.values():
        for origin, destinations in od.items():
            if not in_box(origin):
                continue
            for destination, value in destinations.items():
                if origin != destination and in_box(destination):
                    totals[(origin, destination)] += float(value)
    top_pairs = sorted(totals, key=totals.get, reverse=True)[:12]
    grids = sorted({grid for pair in top_pairs for grid in pair},
                   key=lambda grid: parse_grid(grid))
    grid_index = {grid: i for i, grid in enumerate(grids)}

    def monthly_matrix(records: dict[datetime, dict[str, dict[str, float]]]) -> np.ndarray:
        """列為起點、欄為終點，數值為該月有效預測日的日平均。"""

        matrix = np.zeros((len(grids), len(grids)), dtype=float)
        for od in records.values():
            for origin in grids:
                for destination, value in od.get(origin, {}).items():
                    if destination in grid_index and destination != origin:
                        matrix[grid_index[origin], grid_index[destination]] += float(value)
        return matrix / len(records)

    feb_matrix, mar_matrix = monthly_matrix(feb), monthly_matrix(mar)
    change = mar_matrix - feb_matrix
    # 同格移動在原資料占多數；主圖只畫跨格網流向，以免對角線掩蓋其他路徑。
    for matrix in (feb_matrix, mar_matrix, change):
        np.fill_diagonal(matrix, np.nan)
    vmax = float(np.nanmax([feb_matrix, mar_matrix]))
    delta_max = max(float(np.nanmax(np.abs(change))), 1e-6)
    fig, axes = plt.subplots(1, 3, figsize=(17, 6))
    for ax, matrix, title in zip(
        axes, (feb_matrix, mar_matrix, change),
        ("2 月預測日平均", "3 月預測日平均", "3 月減 2 月"),
    ):
        if title == "3 月減 2 月":
            art = ax.imshow(matrix, cmap="RdBu_r",
                            norm=TwoSlopeNorm(vmin=-delta_max, vcenter=0, vmax=delta_max))
        else:
            art = ax.imshow(matrix, cmap="YlOrRd", vmin=0, vmax=vmax)
        ax.set_xticks(range(len(grids)), grids, rotation=90)
        ax.set_yticks(range(len(grids)), grids)
        ax.set(title=title, xlabel="終點格網", ylabel="起點格網")
        fig.colorbar(art, ax=ax, fraction=0.046, pad=0.04,
                     label="日平均人流（正規化單位）")
    fig.suptitle("評分框內主要格網：有方向 OD 人流矩陣（對角線同格移動不顯示）")
    fig.tight_layout()
    fig.savefig(args.output / "20_補值OD起終點矩陣.png", dpi=180)
    plt.close(fig)

    # 同一組 OD 在已知月份與缺失月份分色繪圖，避免將預測當成觀測。
    start, end = datetime(2024, 1, 1), datetime(2024, 4, 30)
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
    for ax, pair in zip(axes.flat, top_pairs[:4]):
        observed_values = [pair_value(observed[day], pair) if day in observed else np.nan
                           for day in days]
        predicted_values = [pair_value(predicted[day], pair) if day in predicted else np.nan
                            for day in days]
        ax.axvspan(datetime(2024, 2, 1), datetime(2024, 4, 1),
                   color="#f0ad4e", alpha=0.12)
        ax.plot(days, observed_values, color="#286090", linewidth=1.4, label="觀測")
        ax.plot(days, predicted_values, color="#d05a32", linewidth=1.8,
                marker="o", markersize=2.2, label="Ridge v3 預測")
        ax.set(title=f"{pair[0]} → {pair[1]}",
               ylabel="OD 人流（正規化單位）")
        ax.grid(alpha=0.2)
    axes[0, 0].legend()
    for ax in axes[-1]:
        ax.set_xlabel("日期")
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
    fig.suptitle("主要有方向跨格網 OD：1 月與 4 月觀測、2～3 月預測")
    fig.tight_layout()
    fig.savefig(args.output / "21_主要OD逐日人流變化.png", dpi=180)
    plt.close(fig)
    print(f"已輸出兩張 OD 人流圖；矩陣含 {len(grids)} 個主要格網")


if __name__ == "__main__":
    main()
