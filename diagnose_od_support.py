"""檢查雙側 Ridge 補值的 OD 數量落差，分解門檻與候選集合的影響。"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from compare_imputation import scores, two_sided_prediction
from forecast_missing import collect_training_data
from run_analysis import configure_chinese_font
from src.humob_data import parse_grid


def main() -> None:
    configure_chinese_font()
    dates, pairs, targets = collect_training_data(Path("humob2026-dataset.tsv"))
    box = np.asarray([
        all(30 <= parse_grid(grid)[1] <= 70 and 35 <= parse_grid(grid)[0] <= 70 for grid in pair)
        for pair in pairs
    ])
    gaps = [
        (datetime(2024, 5, 1), datetime(2024, 6, 30)),
        (datetime(2024, 6, 1), datetime(2024, 7, 31)),
        (datetime(2024, 7, 1), datetime(2024, 8, 31)),
    ]
    results = []
    for start, end in gaps:
        held = np.asarray([start <= day <= end for day in dates])
        train_dates = [day for day, flag in zip(dates, held) if not flag]
        held_dates = [day for day, flag in zip(dates, held) if flag]
        candidate = (targets[~held] > 0).any(axis=0)
        truth = targets[held]
        truth_count = float((truth > 0).sum(axis=1).mean())
        unseen_count = float((truth[:, ~candidate] > 0).sum(axis=1).mean())
        for threshold in [0.3, 0.4, 0.45, 0.5, 0.6, 0.9, 1.2]:
            partial = two_sided_prediction(train_dates, targets[~held][:, candidate],
                                           held_dates, with_pre=False, threshold=threshold)
            pred = np.zeros_like(truth)
            pred[:, candidate] = partial
            positive = pred > 0
            true_positive = np.logical_and(positive, truth > 0).sum()
            precision = float(true_positive / max(positive.sum(), 1))
            recall = float(true_positive / max((truth > 0).sum(), 1))
            result = {
                "缺口": f"{start:%Y-%m-%d}～{end:%Y-%m-%d}",
                "門檻": threshold,
                "觀測每日OD平均": truth_count,
                "預測每日OD平均": float(positive.sum(axis=1).mean()),
                "預測與觀測OD差": float(positive.sum(axis=1).mean() - truth_count),
                "每日OD數量MAE": float(np.abs(positive.sum(axis=1) -
                                               (truth > 0).sum(axis=1)).mean()),
                "訓練期未見OD每日平均": unseen_count,
                "Support_Precision": precision,
                "Support_Recall": recall,
                **scores(pred, truth, box),
            }
            results.append(result)
            print(result, flush=True)
    output = Path("output/tables/雙側Ridge稀疏門檻診斷.csv")
    with output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    # 同時呈現輸出配對數與評分框流量誤差，避免只憑圖形平滑度選門檻。
    thresholds = sorted({row["門檻"] for row in results})
    count_mae = [np.mean([row["每日OD數量MAE"] for row in results if row["門檻"] == t])
                 for t in thresholds]
    box_wape = [np.mean([row["評分框WAPE"] for row in results if row["門檻"] == t])
                for t in thresholds]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(thresholds, count_mae, marker="o")
    axes[0].set(title="每日有效 OD 數量 MAE", xlabel="稀疏輸出門檻",
                ylabel="OD pair 數量（越低越好）")
    axes[1].plot(thresholds, box_wape, marker="o")
    axes[1].set(title="評分框流量 WAPE", xlabel="稀疏輸出門檻",
                ylabel="WAPE（越低越好）")
    for ax in axes:
        ax.axvline(0.4, color="#d05a32", linestyle="--", label="新版 0.4")
        ax.axvline(0.9, color="gray", linestyle=":", label="舊版 0.9")
        ax.grid(alpha=0.2)
        ax.legend()
    fig.suptitle("三段人工缺口：稀疏門檻對 OD 數量與流量誤差的影響")
    fig.tight_layout()
    fig.savefig(Path("output/figures/17_雙側Ridge稀疏門檻比較.png"), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
