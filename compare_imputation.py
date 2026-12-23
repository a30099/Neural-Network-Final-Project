"""比較日期 DNN、震後雙側補值，以及震前輔助補值；輸出獨立驗證與新版預測。"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import Ridge

from run_analysis import configure_chinese_font
from forecast_missing import (
    collect_training_data, enforce_daily_total, nested_sparse_dict, target_dates, train_model,
)
from src.humob_data import date_features, parse_grid


def calendar_matrix(dates: list[datetime], anchor: datetime) -> np.ndarray:
    """週期與距離邊界的日數；時間差限制在 60 日內，降低遠距外推。"""

    return np.asarray([
        [1.0] + [float(date.weekday() == weekday) for weekday in range(6)]
        + [float(np.clip((date - anchor).days / 30.0, -2.0, 2.0))]
        for date in dates
    ], dtype=np.float32)


def two_sided_prediction(
    dates: list[datetime], targets: np.ndarray, wanted: list[datetime],
    *, with_pre: bool, threshold: float = 0.9,
) -> np.ndarray:
    """各自訓練缺口左右兩側的 OD 模型，再依缺口位置平滑混合。"""

    start, end = min(wanted), max(wanted)
    # 固定取缺口前最近 35 個日曆日、缺口後最近 65 個日曆日。
    left_indices = [i for i, day in enumerate(dates) if 0 < (start - day).days <= 35 and day.year >= 2024]
    right_indices = [i for i, day in enumerate(dates) if 0 < (day - end).days <= 65]
    if len(left_indices) < 15 or len(right_indices) < 15:
        raise ValueError("缺口左右有效日不足，無法建立雙側模型")

    # 加入震前資料時只做左側模型的低權重輔助；右側仍只採震後資料。
    pre_indices = [i for i, day in enumerate(dates) if day < datetime(2024, 1, 1)] if with_pre else []
    used_left = pre_indices + left_indices
    left_weights = np.asarray([0.15] * len(pre_indices) + [1.0] * len(left_indices))
    left_anchor = dates[max(left_indices)]
    right_anchor = dates[min(right_indices)]
    left_model = Ridge(alpha=15.0)
    right_model = Ridge(alpha=15.0)
    left_model.fit(
        calendar_matrix([dates[i] for i in used_left], left_anchor),
        np.log1p(targets[used_left]), sample_weight=left_weights,
    )
    right_model.fit(
        calendar_matrix([dates[i] for i in right_indices], right_anchor),
        np.log1p(targets[right_indices]),
    )
    left_values = np.expm1(np.maximum(left_model.predict(calendar_matrix(wanted, left_anchor)), 0))
    right_values = np.expm1(np.maximum(right_model.predict(calendar_matrix(wanted, right_anchor)), 0))
    span = (right_anchor - left_anchor).days
    right_weight = np.asarray([(day - left_anchor).days / span for day in wanted])[:, None]
    prediction = left_values * (1 - right_weight) + right_values * right_weight
    total = float(targets[left_indices + right_indices].sum(axis=1).mean())
    return enforce_daily_total(prediction.astype(np.float32), total, threshold)


def date_dnn_prediction(dates: list[datetime], targets: np.ndarray, wanted: list[datetime], epochs: int) -> np.ndarray:
    """重跑目前日期 DNN，僅以該次遮蔽以外的日期訓練。"""

    origin = min(dates)
    x = np.stack([date_features(day, origin) for day in dates])
    model, _ = train_model(x, targets, epochs=epochs, seed=42)
    model.eval()
    with torch.no_grad():
        output = model(torch.from_numpy(np.stack([date_features(day, origin) for day in wanted]))).numpy()
    return enforce_daily_total(np.expm1(output), float(targets.sum(axis=1).mean()), 0.9)


def scores(pred: np.ndarray, truth: np.ndarray, bbox_columns: np.ndarray) -> dict[str, float]:
    """所有 OD 與評分框 OD 的 WAPE，並檢查稀疏 support。"""

    err = np.abs(pred - truth)
    tp = np.logical_and(pred > 0, truth > 0).sum()
    precision = tp / max((pred > 0).sum(), 1)
    recall = tp / max((truth > 0).sum(), 1)
    return {
        "全域WAPE": float(err.sum() / truth.sum()),
        "評分框WAPE": float(err[:, bbox_columns].sum() / truth[:, bbox_columns].sum()),
        "非零OD_F1": float(2 * precision * recall / (precision + recall)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="比較震後兩側與震前輔助補值")
    parser.add_argument("--dataset", type=Path, default=Path("humob2026-dataset.tsv"))
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--dnn-epochs", type=int, default=100)
    args = parser.parse_args()
    configure_chinese_font()

    dates, pairs, targets = collect_training_data(args.dataset)
    bbox_columns = np.asarray([
        all(30 <= parse_grid(grid)[1] <= 70 and 35 <= parse_grid(grid)[0] <= 70 for grid in pair)
        for pair in pairs
    ])
    # 模擬長達兩個月的連續缺口；每次只由遮蔽以外的資料建立 OD 候選集合。
    gaps = [
        ("2024-05-01", "2024-06-30"),
        ("2024-06-01", "2024-07-31"),
        ("2024-07-01", "2024-08-31"),
    ]
    results = []
    for first, last in gaps:
        start, end = datetime.fromisoformat(first), datetime.fromisoformat(last)
        held = np.asarray([start <= day <= end for day in dates])
        train_dates = [day for day, flag in zip(dates, held) if not flag]
        truth = targets[held]
        # 訓練期間未曾出現的 pair 不能成為模型輸出；評估時仍保留其真值。
        known_columns = (targets[~held] > 0).any(axis=0)
        train_targets = targets[~held][:, known_columns]
        wanted = [day for day, flag in zip(dates, held) if flag]
        for name in ["日期DNN", "震後雙側", "震前輔助雙側"]:
            if name == "日期DNN":
                partial = date_dnn_prediction(train_dates, train_targets, wanted, args.dnn_epochs)
            else:
                partial = two_sided_prediction(train_dates, train_targets, wanted, with_pre=name == "震前輔助雙側")
            prediction = np.zeros_like(truth)
            prediction[:, known_columns] = partial
            results.append({"遮蔽區間": f"{first}～{last}", "模型": name, **scores(prediction, truth, bbox_columns)})
            print(results[-1])

    tables, figures = args.output / "tables", args.output / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    with (tables / "補值模型比較.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader(); writer.writerows(results)

    names = ["日期DNN", "震後雙側", "震前輔助雙側"]
    means = {name: float(np.mean([r["評分框WAPE"] for r in results if r["模型"] == name])) for name in names}
    fig, ax = plt.subplots(figsize=(9, 5))
    positions = np.arange(len(gaps))
    for j, name in enumerate(names):
        ax.bar(positions + (j - 1) * 0.25, [r["評分框WAPE"] for r in results if r["模型"] == name], 0.24, label=name)
    ax.set_xticks(positions, [f"{start[5:7]}～{end[5:7]}月" for start, end in gaps])
    ax.set(title="連續兩個月缺口：評分框內 OD 誤差（越低越好）", xlabel="人工遮蔽區間", ylabel="WAPE")
    ax.legend(); ax.grid(axis="y", alpha=0.2)
    fig.tight_layout(); fig.savefig(figures / "12_補值模型比較.png", dpi=180); plt.close(fig)

    # 用驗證平均評分框 WAPE 選版本，正式輸出另存檔案，保留原 baseline。
    selected = min(means, key=means.get)
    wanted = target_dates()
    if selected == "日期DNN":
        final = date_dnn_prediction(dates, targets, wanted, args.dnn_epochs)
    else:
        final = two_sided_prediction(dates, targets, wanted, with_pre=selected == "震前輔助雙側")
    output = args.output / "predictions_202402_202403_v2.tsv"
    with output.open("w", encoding="utf-8", newline="") as file:
        for day, values in zip(wanted, final):
            file.write(f"{day:%Y%m%d}\t{nested_sparse_dict(values, pairs, 0.0)!r}\n")
    metadata = {"選用模型": selected, "平均評分框WAPE": means, "驗證區間": gaps, "輸出天數": len(wanted)}
    output.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print("選用模型：", selected, "平均評分框 WAPE：", means)


if __name__ == "__main__":
    main()
