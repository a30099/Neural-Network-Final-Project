"""以多輸出 DNN 補值 2024 年 2 月至 3 月的稀疏 OD matrix。"""

from __future__ import annotations

import argparse
import ast
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.humob_data import date_features, iter_records
from src.modeling import set_seed


EXCLUDED_TARGET_DATES = {datetime(2024, 2, 2), datetime(2024, 3, 5)}


class ODRegressionDNN(nn.Module):
    """由日期特徵同時估計所有曾出現 OD pair 的 log(1 + 人流量)。"""

    def __init__(self, input_size: int, output_size: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, output_size),
            nn.Softplus(),  # 確保 log 人流預測不會小於零。
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


def collect_training_data(dataset: Path) -> tuple[list[datetime], list[tuple[str, str]], np.ndarray]:
    """建立日期 × OD pair 矩陣；字典未出現的 pair 暫以零表示。"""

    records = [record for record in iter_records(dataset) if record.od is not None]
    pairs = sorted({(o, d) for record in records for o, ds in record.od.items() for d in ds})
    pair_index = {pair: index for index, pair in enumerate(pairs)}
    targets = np.zeros((len(records), len(pairs)), dtype=np.float32)
    for row_index, record in enumerate(records):
        assert record.od is not None
        for origin, destinations in record.od.items():
            for destination, value in destinations.items():
                targets[row_index, pair_index[(origin, destination)]] = float(value)
    return [record.date for record in records], pairs, targets


def train_model(
    features: np.ndarray,
    targets: np.ndarray,
    *,
    epochs: int,
    seed: int,
) -> tuple[ODRegressionDNN, list[float]]:
    """訓練多輸出模型；對非零觀測給較高權重，避免稀疏零值主導訓練。"""

    set_seed(seed)
    x = torch.from_numpy(features.astype(np.float32))
    y = torch.from_numpy(np.log1p(targets).astype(np.float32))
    weights = 1.0 + 4.0 * (y > 0).float()
    model = ODRegressionDNN(x.shape[1], y.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=1e-5)
    history: list[float] = []

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        prediction = model(x)
        loss = (((prediction - y) ** 2) * weights).mean()
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
        if (epoch + 1) % 50 == 0:
            print(f"第 {epoch + 1:4d} epoch，訓練 loss = {history[-1]:.6f}")
    return model, history


def target_dates() -> list[datetime]:
    start = datetime(2024, 2, 1)
    end = datetime(2024, 3, 31)
    result = []
    current = start
    while current <= end:
        if current not in EXCLUDED_TARGET_DATES:
            result.append(current)
        current += timedelta(days=1)
    return result


def nested_sparse_dict(
    values: np.ndarray,
    pairs: list[tuple[str, str]],
    threshold: float,
) -> dict[str, dict[str, float]]:
    """把向量還原成原始巢狀字典，並移除低於門檻的微小預測。"""

    result: dict[str, dict[str, float]] = {}
    for value, (origin, destination) in zip(values, pairs):
        if value <= threshold:
            continue
        result.setdefault(origin, {})[destination] = float(value)
    return result


def continuous_gap_backtest(
    dates: list[datetime],
    features: np.ndarray,
    targets: np.ndarray,
    *,
    epochs: int,
    threshold: float,
    seed: int,
) -> dict[str, float | int | str]:
    """人工遮蔽 2024/06/01–07/31，模擬 2–3 月連續缺口並評估補值能力。"""

    validation_mask = np.asarray(
        [datetime(2024, 6, 1) <= date <= datetime(2024, 7, 31) for date in dates]
    )
    training_mask = ~validation_mask
    model, _ = train_model(
        features[training_mask], targets[training_mask], epochs=epochs, seed=seed
    )
    model.eval()
    with torch.no_grad():
        predicted_log = model(torch.from_numpy(features[validation_mask].astype(np.float32))).numpy()
    predicted = np.expm1(predicted_log)
    target_total = float(targets[training_mask].sum(axis=1).mean())
    predicted = enforce_daily_total(predicted, target_total, threshold)
    actual = targets[validation_mask]
    actual_nonzero = actual > 0
    predicted_nonzero = predicted > 0

    # 同時回報數值誤差與稀疏 OD support 的辨識效果。
    log_mae_all = float(np.mean(np.abs(np.log1p(predicted) - np.log1p(actual))))
    log_mae_observed = float(
        np.mean(np.abs(np.log1p(predicted[actual_nonzero]) - np.log1p(actual[actual_nonzero])))
    )
    wape = float(np.abs(predicted - actual).sum() / actual.sum())
    true_positive = int(np.logical_and(actual_nonzero, predicted_nonzero).sum())
    support_precision = true_positive / max(int(predicted_nonzero.sum()), 1)
    support_recall = true_positive / max(int(actual_nonzero.sum()), 1)
    support_f1 = 2 * support_precision * support_recall / max(support_precision + support_recall, 1e-12)
    return {
        "驗證區間": "2024-06-01~2024-07-31",
        "驗證有效天數": int(validation_mask.sum()),
        "Log1p_MAE_全部OD": log_mae_all,
        "Log1p_MAE_實際非零OD": log_mae_observed,
        "WAPE": wape,
        "OD_support_precision": support_precision,
        "OD_support_recall": support_recall,
        "OD_support_F1": support_f1,
    }


def enforce_daily_total(values: np.ndarray, target_total: float, threshold: float) -> np.ndarray:
    """套用稀疏門檻後重新縮放，使每日總量符合資料集的固定正規化總量。"""

    adjusted = values.copy()
    # 縮放可能讓原本略高於門檻的值再次低於門檻，因此重複剪枝與縮放直到穩定。
    for _ in range(10):
        previous_nonzero = adjusted > 0
        adjusted[adjusted < threshold] = 0.0
        row_sums = adjusted.sum(axis=1, keepdims=True)
        if np.any(row_sums <= 0):
            raise ValueError("預測套用門檻後出現全零日期，請降低 threshold")
        adjusted = adjusted * (target_total / row_sums)
        if np.array_equal(previous_nonzero, adjusted >= threshold):
            break
    # 最後再做一次縮放，降低 float32 累積誤差。
    adjusted[adjusted < threshold] = 0.0
    return adjusted * (target_total / adjusted.sum(axis=1, keepdims=True))


def main() -> None:
    parser = argparse.ArgumentParser(description="預測 2024 年 2~3 月 OD 人流")
    parser.add_argument("--dataset", type=Path, default=Path("humob2026-dataset.tsv"))
    parser.add_argument("--output", type=Path, default=Path("output/predictions_202402_202403.tsv"))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--backtest-epochs", type=int, default=100)
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dates, pairs, targets = collect_training_data(args.dataset)
    origin_date = min(dates)
    features = np.stack([date_features(date, origin_date) for date in dates])
    backtest = continuous_gap_backtest(
        dates, features, targets,
        epochs=args.backtest_epochs, threshold=args.threshold, seed=args.seed,
    )
    print("連續缺口 backtest：", backtest)
    model, history = train_model(features, targets, epochs=args.epochs, seed=args.seed)

    wanted_dates = target_dates()
    wanted_features = np.stack([date_features(date, origin_date) for date in wanted_dates])
    model.eval()
    with torch.no_grad():
        predicted_log = model(torch.from_numpy(wanted_features.astype(np.float32))).numpy()
    predictions = np.expm1(predicted_log)
    # 原資料每天的 OD 總量幾乎完全相同，這是供應者的正規化約束。
    # 神經網路先學習各 OD 的相對分布，再將每日總量校正回訓練資料平均值。
    normalized_daily_total = float(targets.sum(axis=1).mean())
    predictions = enforce_daily_total(predictions, normalized_daily_total, args.threshold)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        for date, row in zip(wanted_dates, predictions):
            prediction_dict = nested_sparse_dict(row, pairs, 0.0)
            file.write(f"{date:%Y%m%d}\t{prediction_dict!r}\n")

    metadata = {
        "資料列數": len(dates),
        "模型OD數量": len(pairs),
        "預測天數": len(wanted_dates),
        "排除日期": sorted(d.strftime("%Y%m%d") for d in EXCLUDED_TARGET_DATES),
        "輸出門檻": args.threshold,
        "每日正規化總量": normalized_daily_total,
        "最後訓練loss": history[-1],
        "連續缺口backtest": backtest,
    }
    with args.output.with_suffix(".json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)
    print(f"完成：已輸出 {len(wanted_dates)} 天、{len(pairs)} 個候選 OD pair。")


if __name__ == "__main__":
    main()

