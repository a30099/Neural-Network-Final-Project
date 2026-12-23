"""以缺口前後兩個 DNN 補值 OD，並與既有日期 DNN、雙側 Ridge 比較。"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from compare_imputation import calendar_matrix, scores
from forecast_missing import collect_training_data, enforce_daily_total, nested_sparse_dict, target_dates
from src.humob_data import parse_grid
from src.modeling import set_seed


class SideDNN(nn.Module):
    """小型多輸出 DNN；輸入為星期與相對邊界日期，輸出各 OD 的 log1p 值。"""

    def __init__(self, input_size: int, output_size: int, hidden_sizes: tuple[int, ...] = (32,), activation: str = "relu"):
        super().__init__()
        layers: list[nn.Module] = []
        width = input_size
        for hidden in hidden_sizes:
            layers.extend([nn.Linear(width, hidden), nn.ReLU() if activation == "relu" else nn.Tanh()])
            width = hidden
        layers.extend([nn.Linear(width, output_size), nn.Softplus()])
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def fit_side(x: np.ndarray, y: np.ndarray, epochs: int, seed: int,
             hidden_sizes: tuple[int, ...] = (32,), activation: str = "relu") -> SideDNN:
    """只以該側觀測訓練；非零值加權，緩解稀疏 OD 的零值主導。"""

    set_seed(seed)
    model = SideDNN(x.shape[1], y.shape[1], hidden_sizes, activation)
    xt = torch.from_numpy(x.astype(np.float32))
    yt = torch.from_numpy(np.log1p(y).astype(np.float32))
    # 輸出維度遠多於訓練日數：先以每個 OD 的平均 log 人流初始化，
    # 避免隨機初始值令高流量 OD 在有限 epochs 內無法學到合理尺度。
    with torch.no_grad():
        final_layer = model.network[-2]
        assert isinstance(final_layer, nn.Linear)
        final_layer.weight.zero_()
        mean_log = yt.mean(dim=0).clamp_min(1e-4)
        final_layer.bias.copy_(torch.log(torch.expm1(mean_log)))
    weights = 1.0 + 4.0 * (yt > 0).float()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    for _ in range(epochs):
        optimizer.zero_grad()
        prediction = model(xt)
        loss = (weights * (prediction - yt).square()).mean()
        loss.backward()
        optimizer.step()
    model.eval()
    return model


def predict_two_sides(
    dates: list[datetime], targets: np.ndarray, wanted: list[datetime], epochs: int,
    *, hidden_sizes: tuple[int, ...] = (32,), activation: str = "relu", use_relative_day: bool = True,
) -> np.ndarray:
    """缺口左、右各訓練一個 DNN，按距離邊界的比例融合。"""

    start, end = min(wanted), max(wanted)
    left = [i for i, day in enumerate(dates) if 0 < (start - day).days <= 35 and day.year >= 2024]
    right = [i for i, day in enumerate(dates) if 0 < (day - end).days <= 65]
    if len(left) < 15 or len(right) < 15:
        raise ValueError("雙側 DNN 需要缺口前後各至少 15 個有效日")
    left_anchor, right_anchor = dates[max(left)], dates[min(right)]
    def inputs(day_list: list[datetime], anchor: datetime) -> np.ndarray:
        full = calendar_matrix(day_list, anchor)
        return full if use_relative_day else full[:, :-1].copy()

    left_model = fit_side(inputs([dates[i] for i in left], left_anchor), targets[left], epochs, 42, hidden_sizes, activation)
    right_model = fit_side(inputs([dates[i] for i in right], right_anchor), targets[right], epochs, 43, hidden_sizes, activation)
    with torch.no_grad():
        left_values = np.expm1(left_model(torch.from_numpy(inputs(wanted, left_anchor))).numpy())
        right_values = np.expm1(right_model(torch.from_numpy(inputs(wanted, right_anchor))).numpy())
    fraction = np.asarray([
        (day - left_anchor).days / (right_anchor - left_anchor).days for day in wanted
    ], dtype=np.float32)[:, None]
    blended = left_values * (1 - fraction) + right_values * fraction
    daily_total = float(targets[left + right].sum(axis=1).mean())
    return enforce_daily_total(blended, daily_total, threshold=0.9)


def main() -> None:
    parser = argparse.ArgumentParser(description="雙側 DNN 長缺口驗證與 58 日補值")
    parser.add_argument("--dataset", type=Path, default=Path("humob2026-dataset.tsv"))
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--epochs", type=int, default=150)
    args = parser.parse_args()

    dates, pairs, targets = collect_training_data(args.dataset)
    bbox = np.asarray([
        all(30 <= parse_grid(g)[1] <= 70 and 35 <= parse_grid(g)[0] <= 70 for g in pair)
        for pair in pairs
    ])
    gaps = [("2024-05-01", "2024-06-30"), ("2024-06-01", "2024-07-31"), ("2024-07-01", "2024-08-31")]
    results = []
    for first, last in gaps:
        start, end = datetime.fromisoformat(first), datetime.fromisoformat(last)
        held = np.asarray([start <= date <= end for date in dates])
        train_dates = [date for date, flag in zip(dates, held) if not flag]
        candidate = (targets[~held] > 0).any(axis=0)
        held_dates = [date for date, flag in zip(dates, held) if flag]
        partial = predict_two_sides(train_dates, targets[~held][:, candidate], held_dates, args.epochs)
        prediction = np.zeros_like(targets[held])
        prediction[:, candidate] = partial
        results.append({"遮蔽區間": f"{first}～{last}", "模型": "震後雙側DNN", **scores(prediction, targets[held], bbox)})
        print(results[-1])

    tables, figures = args.output / "tables", args.output / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    with (tables / "雙側DNN補值驗證.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader(); writer.writerows(results)

    with (tables / "補值模型比較.csv").open("r", encoding="utf-8-sig", newline="") as file:
        old = list(csv.DictReader(file))
    model_names = ["日期DNN", "震後雙側", "震前輔助雙側", "震後雙側DNN"]
    fig, ax = plt.subplots(figsize=(10, 5))
    from run_analysis import configure_chinese_font
    configure_chinese_font()
    x = np.arange(3)
    for j, name in enumerate(model_names):
        source = results if name == "震後雙側DNN" else old
        values = [float(r["評分框WAPE"]) for r in source if r["模型"] == name]
        ax.bar(x + (j - 1.5) * 0.2, values, 0.19, label=name)
    ax.set_xticks(x, ["05～06月", "06～07月", "07～08月"])
    ax.set(title="四種補值模型的評分框 WAPE", xlabel="人工遮蔽區間", ylabel="WAPE（越低越好）")
    ax.legend(); ax.grid(axis="y", alpha=0.2)
    fig.tight_layout(); fig.savefig(figures / "13_雙側DNN補值比較.png", dpi=180); plt.close(fig)

    wanted = target_dates()
    prediction = predict_two_sides(dates, targets, wanted, args.epochs)
    output = args.output / "predictions_202402_202403_two_sided_dnn.tsv"
    with output.open("w", encoding="utf-8", newline="") as file:
        for day, values in zip(wanted, prediction):
            file.write(f"{day:%Y%m%d}\t{nested_sparse_dict(values, pairs, 0.0)!r}\n")
    metadata = {
        "模型": "震後雙側DNN", "訓練epochs": args.epochs,
        "驗證評分框WAPE平均": float(np.mean([r["評分框WAPE"] for r in results])),
        "驗證非零OD_F1平均": float(np.mean([r["非零OD_F1"] for r in results])),
        "預測天數": len(wanted),
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(metadata)


if __name__ == "__main__":
    main()
