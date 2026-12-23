"""第二輪 DNN 控制變因實驗：輸入、神經元、層數、activation 與 dropout。"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.humob_data import BASELINE_FEATURES, IMPROVED_FEATURES
from src.modeling import cross_validate_dnn


# 第一輪的五項特徵為基準。第二輪首先「只增加輸入」，固定一層 16 神經元。
# 核心五項取自震前後變化較明顯的分布與空間特徵。
CORE_ADDITIONS = [
    "未知區域流量比例",
    "同格移動比例",
    "OD熵",
    "前10大OD占比",
    "評分框內流量比例",
]


def read_classification_rows(path: Path) -> list[dict[str, str]]:
    """讀取既有每日特徵表，僅取 2023/12 與 2024/01 的有效日期。"""

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return [
            row for row in csv.DictReader(file)
            if row["日期"].startswith(("2023-12", "2024-01"))
        ]


def configure_font() -> None:
    plt.rcParams["font.sans-serif"] = [
        "Microsoft JhengHei", "Noto Sans CJK TC", "Noto Sans TC", "DejaVu Sans"
    ]
    plt.rcParams["axes.unicode_minus"] = False


def main() -> None:
    parser = argparse.ArgumentParser(description="第二輪 DNN 控制變因實驗")
    parser.add_argument("--features", type=Path, default=Path("output/tables/每日特徵.csv"))
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 52, 62])
    args = parser.parse_args()
    configure_font()

    rows = read_classification_rows(args.features)
    labels = np.asarray([int(row["時期"] == "地震後") for row in rows], dtype=np.int64)
    groups = np.asarray([
        datetime.strptime(row["日期"], "%Y-%m-%d").strftime("%G-%V") for row in rows
    ])
    feature_sets = {
        "基準5項": BASELINE_FEATURES,
        "核心10項": BASELINE_FEATURES + CORE_ADDITIONS,
        "完整14項": IMPROVED_FEATURES,
    }

    # 每個比較家族都指定一個共同參照；同一組 seed 使用同樣的週分組切分。
    experiments = [
        ("輸入數量", "基準5項", "基準5項", [16], "relu", 0.0),
        ("輸入數量", "核心10項", "核心10項", [16], "relu", 0.0),
        ("輸入數量", "完整14項", "完整14項", [16], "relu", 0.0),
        ("神經元數", "8", "核心10項", [8], "relu", 0.0),
        ("神經元數", "16", "核心10項", [16], "relu", 0.0),
        ("神經元數", "32", "核心10項", [32], "relu", 0.0),
        ("模型層數", "1層16", "核心10項", [16], "relu", 0.0),
        ("模型層數", "2層16+16", "核心10項", [16, 16], "relu", 0.0),
        ("模型層數", "3層16+16+16", "核心10項", [16, 16, 16], "relu", 0.0),
        ("Activation", "ReLU", "核心10項", [16], "relu", 0.0),
        ("Activation", "Tanh", "核心10項", [16], "tanh", 0.0),
        ("Activation", "LeakyReLU", "核心10項", [16], "leaky_relu", 0.0),
        ("Dropout", "0.0", "核心10項", [16], "relu", 0.0),
        ("Dropout", "0.2", "核心10項", [16], "relu", 0.2),
        ("Dropout", "0.4", "核心10項", [16], "relu", 0.4),
    ]

    # 重複設定只訓練一次；圖上仍將它列為各家族的共同參照。
    cache = {}
    detailed = []
    summaries = []
    for family, variant, input_name, hidden, activation, dropout in experiments:
        key = (input_name, tuple(hidden), activation, dropout)
        if key not in cache:
            matrix = np.asarray(
                [[float(row[name]) for name in feature_sets[input_name]] for row in rows],
                dtype=np.float64,
            )
            cache[key] = [
                cross_validate_dnn(
                    matrix, labels, hidden_sizes=hidden, activation=activation,
                    dropout=dropout, epochs=args.epochs, seed=seed, groups=groups,
                ) for seed in args.seeds
            ]
        for seed, result in zip(args.seeds, cache[key]):
            detailed.append({
                "實驗類別": family, "設定": variant, "輸入特徵組": input_name,
                "輸入數量": len(feature_sets[input_name]), "隱藏層": "+".join(map(str, hidden)),
                "Activation": activation, "Dropout": dropout, "Seed": seed,
                **result.metrics,
            })
        record = {"實驗類別": family, "設定": variant, "輸入數量": len(feature_sets[input_name])}
        for metric in ("Accuracy", "F1", "ROC_AUC"):
            scores = np.asarray([result.metrics[metric] for result in cache[key]])
            record[f"{metric}平均"] = float(scores.mean())
            record[f"{metric}標準差"] = float(scores.std(ddof=1)) if len(scores) > 1 else 0.0
        summaries.append(record)

    tables = args.output / "tables"
    figures = args.output / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    for filename, content in [
        ("第二輪逐次實驗.csv", detailed), ("第二輪消融摘要.csv", summaries)
    ]:
        with (tables / filename).open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(content[0]))
            writer.writeheader()
            writer.writerows(content)

    families = ["輸入數量", "神經元數", "模型層數", "Activation", "Dropout"]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, family in zip(axes.flat, families):
        subset = [row for row in summaries if row["實驗類別"] == family]
        positions = np.arange(len(subset))
        ax.bar(
            positions, [row["F1平均"] for row in subset],
            yerr=[row["F1標準差"] for row in subset], capsize=5, color="#3976a8",
        )
        ax.set_xticks(positions, [row["設定"] for row in subset], rotation=15)
        # 成績集中在 0.8～1.0；縮小縱軸以看清參數差異（圖題明示為 F1）。
        ax.set_ylim(0.75, 1.02)
        ax.set_title(family)
        ax.set_ylabel("F1 平均 ± 標準差")
        ax.grid(axis="y", alpha=0.2)
    axes.flat[-1].axis("off")
    fig.suptitle("第二輪控制變因比較（3 個隨機種子、按週分組五折驗證）")
    fig.tight_layout()
    fig.savefig(figures / "10_第二輪控制變因比較.png", dpi=180)
    plt.close(fig)

    # 散點保留每個 seed 的差異，避免只呈現平均掩蓋小樣本不穩定性。
    fig, ax = plt.subplots(figsize=(11, 6))
    selected = [row for row in detailed if row["實驗類別"] == "輸入數量"]
    for offset, seed in zip(np.linspace(-0.08, 0.08, len(args.seeds)), args.seeds):
        seed_rows = [row for row in selected if row["Seed"] == seed]
        ax.scatter(
            np.arange(len(seed_rows)) + offset,
            [row["F1"] for row in seed_rows], s=70, label=f"seed {seed}",
        )
    ax.set_xticks(range(3), list(feature_sets))
    ax.set(title="主要修正：增加輸入特徵的 F1 變化", ylabel="按週分組交叉驗證 F1", ylim=(0.75, 1.02))
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "11_第二輪輸入特徵消融.png", dpi=180)
    plt.close(fig)

    print("完成第二輪控制變因實驗：")
    for row in summaries:
        print(f"{row['實驗類別']} {row['設定']}: F1={row['F1平均']:.3f} ± {row['F1標準差']:.3f}, AUC={row['ROC_AUC平均']:.3f}")


if __name__ == "__main__":
    main()
