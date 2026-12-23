"""雙側 DNN 補值消融實驗：每次只改一項參數，三段長缺口共同評估。"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from compare_imputation import scores
from forecast_missing import collect_training_data
from run_analysis import configure_chinese_font
from src.humob_data import parse_grid
from two_sided_dnn import predict_two_sides


def main() -> None:
    parser = argparse.ArgumentParser(description="雙側 DNN 補值參數比較")
    parser.add_argument("--dataset", type=Path, default=Path("humob2026-dataset.tsv"))
    parser.add_argument("--output", type=Path, default=Path("output"))
    args = parser.parse_args()
    configure_chinese_font()
    dates, pairs, targets = collect_training_data(args.dataset)
    box = np.asarray([
        all(30 <= parse_grid(g)[1] <= 70 and 35 <= parse_grid(g)[0] <= 70 for g in pair)
        for pair in pairs
    ])
    gaps = [
        (datetime(2024, 5, 1), datetime(2024, 6, 30)),
        (datetime(2024, 6, 1), datetime(2024, 7, 31)),
        (datetime(2024, 7, 1), datetime(2024, 8, 31)),
    ]
    # 參照設定：8 項輸入、一層 32 神經元、ReLU、150 epochs。
    # 同一組參照在各比較家族重複呈現，但計算時會重用結果。
    variants = [
        ("輸入數量", "7項：星期", False, (32,), "relu", 150),
        ("輸入數量", "8項：星期＋距邊界日數", True, (32,), "relu", 150),
        ("神經元數", "16", True, (16,), "relu", 150),
        ("神經元數", "32", True, (32,), "relu", 150),
        ("神經元數", "64", True, (64,), "relu", 150),
        ("模型層數", "1層32", True, (32,), "relu", 150),
        ("模型層數", "2層32＋16", True, (32, 16), "relu", 150),
        ("Activation", "ReLU", True, (32,), "relu", 150),
        ("Activation", "Tanh", True, (32,), "tanh", 150),
        ("訓練輪數", "75 epochs", True, (32,), "relu", 75),
        ("訓練輪數", "150 epochs", True, (32,), "relu", 150),
        ("訓練輪數", "250 epochs", True, (32,), "relu", 250),
    ]

    cache: dict[tuple[bool, tuple[int, ...], str, int], list[dict[str, float]]] = {}
    details = []
    summary = []
    for family, label, use_day, hidden, activation, epochs in variants:
        key = (use_day, hidden, activation, epochs)
        if key not in cache:
            gap_scores = []
            for start, end in gaps:
                held = np.asarray([start <= day <= end for day in dates])
                train_dates = [day for day, flag in zip(dates, held) if not flag]
                held_dates = [day for day, flag in zip(dates, held) if flag]
                candidate = (targets[~held] > 0).any(axis=0)
                # 遮蔽期才出現的 OD pair 仍納入誤差，模型不可先見其 support。
                partial = predict_two_sides(
                    train_dates, targets[~held][:, candidate], held_dates, epochs,
                    hidden_sizes=hidden, activation=activation, use_relative_day=use_day,
                )
                prediction = np.zeros_like(targets[held])
                prediction[:, candidate] = partial
                gap_scores.append(scores(prediction, targets[held], box))
            cache[key] = gap_scores
            print(f"完成 {family} {label}：評分框 WAPE = " + ", ".join(f"{s['評分框WAPE']:.4f}" for s in gap_scores), flush=True)
        for (start, end), result in zip(gaps, cache[key]):
            details.append({
                "實驗類別": family, "設定": label, "缺口": f"{start:%Y-%m-%d}～{end:%Y-%m-%d}",
                "輸入數量": 8 if use_day else 7, "隱藏層": "+".join(map(str, hidden)),
                "Activation": activation, "Epochs": epochs, **result,
            })
        summary.append({
            "實驗類別": family, "設定": label,
            "評分框WAPE平均": float(np.mean([r["評分框WAPE"] for r in cache[key]])),
            "評分框WAPE標準差": float(np.std([r["評分框WAPE"] for r in cache[key]], ddof=1)),
            "全域WAPE平均": float(np.mean([r["全域WAPE"] for r in cache[key]])),
            "非零OD_F1平均": float(np.mean([r["非零OD_F1"] for r in cache[key]])),
        })

    tables, figures = args.output / "tables", args.output / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    for filename, rows in [("雙側DNN參數逐次實驗.csv", details), ("雙側DNN參數摘要.csv", summary)]:
        with (tables / filename).open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)

    families = ["輸入數量", "神經元數", "模型層數", "Activation", "訓練輪數"]
    baseline = next(r["評分框WAPE平均"] for r in summary
                    if r["實驗類別"] == "神經元數" and r["設定"] == "32")
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    for ax, family in zip(axes.flat, families):
        subset = [r for r in summary if r["實驗類別"] == family]
        x = np.arange(len(subset))
        # 用點及誤差棒呈現細微差異，避免長條圖由零起算而看不清比較結果。
        ax.errorbar(x, [r["評分框WAPE平均"] for r in subset],
                    yerr=[r["評分框WAPE標準差"] for r in subset],
                    fmt="o-", capsize=4, linewidth=2)
        ax.axhline(baseline, color="gray", linestyle="--", alpha=0.6)
        ax.set_xticks(x, [r["設定"] for r in subset], rotation=15)
        ax.set(title=family, ylabel="評分框 WAPE 平均 ± 標準差（越低越好）", ylim=(0.155, 0.19))
        ax.grid(axis="y", alpha=0.2)
    axes.flat[-1].axis("off")
    fig.suptitle("雙側 DNN 補值模型：控制變因實驗（三段連續缺口；虛線為參照設定）")
    fig.tight_layout(); fig.savefig(figures / "14_雙側DNN參數比較.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    selected = [r for r in details if r["實驗類別"] == "輸入數量"]
    for i, label in enumerate(["7項：星期", "8項：星期＋距邊界日數"]):
        values = [r["評分框WAPE"] for r in selected if r["設定"] == label]
        ax.plot(range(3), values, marker="o", label=label)
    ax.set_xticks(range(3), ["05～06月", "06～07月", "07～08月"])
    ax.set(title="輸入特徵消融：各人工缺口的評分框 WAPE", xlabel="人工遮蔽區間", ylabel="WAPE（越低越好）")
    ax.legend(); ax.grid(alpha=0.2)
    fig.tight_layout(); fig.savefig(figures / "15_雙側DNN輸入消融.png", dpi=180); plt.close(fig)
    print("摘要：")
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
