"""執行地震前後 EDA、DNN baseline 與第二輪參數實驗。"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
from sklearn.decomposition import PCA
from sklearn.metrics import RocCurveDisplay
from sklearn.preprocessing import StandardScaler

from src.humob_data import (
    BASELINE_FEATURES,
    IMPROVED_FEATURES,
    build_daily_feature_table,
    period_outflow_heatmaps,
    write_feature_csv,
)
from src.modeling import CVResult, cross_validate_dnn


def configure_chinese_font() -> None:
    """依序嘗試 Windows 與常見開源繁中字型。"""

    plt.rcParams["font.sans-serif"] = [
        "Microsoft JhengHei",
        "Noto Sans CJK TC",
        "Noto Sans TC",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def matrix(rows: list[dict[str, float | str]], names: list[str]) -> np.ndarray:
    return np.asarray([[float(row[name]) for name in names] for row in rows], dtype=np.float64)


def save_time_series(rows: list[dict[str, float | str]], output: Path) -> None:
    # 總人流量被供應者逐日正規化成常數，因此改畫可反映每日結構變化的 OD 數量。
    # 先補出完整日曆；缺少或 NA 的日期用 NaN，避免折線跨過缺口造成誤解。
    values_by_date = {
        datetime.strptime(str(row["日期"]), "%Y-%m-%d"): float(row["OD數量"])
        for row in rows
    }
    start, end = min(values_by_date), max(values_by_date)
    dates: list[datetime] = []
    totals: list[float] = []
    current = start
    while current <= end:
        dates.append(current)
        totals.append(values_by_date.get(current, np.nan))
        current += timedelta(days=1)
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(dates, totals, linewidth=1.2, color="#286090")
    ax.axvline(datetime(2024, 1, 1), color="#c9302c", linestyle="--", label="2024/01/01 能登半島地震")
    ax.axvspan(datetime(2024, 2, 1), datetime(2024, 3, 31), color="#f0ad4e", alpha=0.18, label="待預測缺口")
    ax.set(title="每日有效 OD 數量與資料缺口", xlabel="日期", ylabel="有效 OD pair 數量")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def save_boxplots(class_rows: list[dict[str, float | str]], output: Path) -> None:
    # 選擇前後期效果較明顯的特徵；每日總量是固定常數，不放入比較圖。
    selected = ["起點格網數", "最大OD人流", "同格移動比例", "前10大OD占比"]
    labels = [0 if row["時期"] == "地震前" else 1 for row in class_rows]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, feature in zip(axes.ravel(), selected):
        before = [float(r[feature]) for r, y in zip(class_rows, labels) if y == 0]
        after = [float(r[feature]) for r, y in zip(class_rows, labels) if y == 1]
        ax.boxplot([before, after], tick_labels=["地震前（12月）", "地震後（1月）"], showmeans=True)
        ax.set_title(feature)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("地震前後每日人流特徵比較")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def save_heatmaps(dataset: Path, output: Path) -> None:
    before, after = period_outflow_heatmaps(dataset)
    difference = after - before
    vmax = max(np.percentile(before, 99), np.percentile(after, 99))
    diff_limit = np.percentile(np.abs(difference), 99)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    images = [
        axes[0].imshow(before, origin="lower", cmap="viridis", vmin=0, vmax=vmax),
        axes[1].imshow(after, origin="lower", cmap="viridis", vmin=0, vmax=vmax),
        axes[2].imshow(difference, origin="lower", cmap="coolwarm", vmin=-diff_limit, vmax=diff_limit),
    ]
    for ax, title in zip(axes, ["地震前：2023年12月", "地震後：2024年1月", "差異：震後－震前"]):
        ax.set(title=title, xlabel="x 格網", ylabel="y 格網")
    fig.colorbar(images[1], ax=axes[:2], shrink=0.8, label="平均每日起點人流")
    fig.colorbar(images[2], ax=axes[2], shrink=0.8, label="人流差異")
    fig.suptitle("地震前後平均每日起點人流熱圖")
    fig.subplots_adjust(left=0.05, right=0.95, bottom=0.1, top=0.86, wspace=0.25)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def save_confusion(result: CVResult, title: str, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(result.confusion, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(result.confusion[i, j]), ha="center", va="center", fontsize=14)
    ax.set(
        xticks=[0, 1], yticks=[0, 1],
        xticklabels=["預測震前", "預測震後"], yticklabels=["實際震前", "實際震後"],
        title=title, xlabel="預測類別", ylabel="實際類別",
    )
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def save_baseline_error_analysis(
    class_rows: list[dict[str, float | str]],
    labels: np.ndarray,
    result: CVResult,
    output: Path,
) -> None:
    """以分數重疊、星期錯誤率與 PCA 呈現第一輪模型的辨識缺點。"""

    probabilities = result.probabilities
    errors = result.predictions != labels
    dates = [datetime.strptime(str(row["日期"]), "%Y-%m-%d") for row in class_rows]
    weekday_names = ["週一", "週二", "週三", "週四", "週五", "週六", "週日"]

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # 左圖：若兩類機率分布重疊，表示單一 0.5 門檻無法穩定區分。
    axes[0].boxplot(
        [probabilities[labels == 0], probabilities[labels == 1]],
        tick_labels=["實際震前", "實際震後"],
        showmeans=True,
    )
    axes[0].axhline(0.5, color="black", linestyle="--", linewidth=1)
    axes[0].set(title="震後機率分布重疊", ylabel="預測為震後的機率", ylim=(-0.03, 1.03))

    # 中圖：用錯誤率而非錯誤次數，避免各星期樣本數不同造成誤解。
    weekday_error_rates = []
    weekday_counts = []
    for weekday in range(7):
        mask = np.asarray([date.weekday() == weekday for date in dates])
        weekday_counts.append(int(mask.sum()))
        weekday_error_rates.append(float(errors[mask].mean()) if mask.any() else 0.0)
    bars = axes[1].bar(weekday_names, weekday_error_rates, color="#d9534f")
    axes[1].set(title="各星期誤判率", ylabel="誤判率", ylim=(0, max(weekday_error_rates) + 0.15))
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0%}"))
    for bar, count in zip(bars, weekday_counts):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"n={count}", ha="center")

    # 右圖：PCA 只用於視覺化特徵是否自然分群，不作為模型訓練輸入。
    standardized = StandardScaler().fit_transform(matrix(class_rows, BASELINE_FEATURES))
    coordinates = PCA(n_components=2).fit_transform(standardized)
    for label, color, name in [(0, "#286090", "震前"), (1, "#f0ad4e", "震後")]:
        mask = labels == label
        axes[2].scatter(coordinates[mask, 0], coordinates[mask, 1], c=color, label=name, alpha=0.75)
    axes[2].scatter(
        coordinates[errors, 0], coordinates[errors, 1],
        facecolors="none", edgecolors="#c9302c", marker="o", s=120, linewidths=2,
        label="Baseline 誤判",
    )
    axes[2].set(title="Baseline 特徵 PCA 分布", xlabel="第一主成分", ylabel="第二主成分")
    axes[2].legend()

    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle("第一輪 DNN Baseline 的辨識缺點")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="HuMob 地震前後人流分析")
    parser.add_argument("--dataset", type=Path, default=Path("humob2026-dataset.tsv"))
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    configure_chinese_font()
    figures = args.output / "figures"
    tables = args.output / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    rows = build_daily_feature_table(args.dataset)
    write_feature_csv(rows, tables / "每日特徵.csv")
    class_rows = [r for r in rows if str(r["日期"]).startswith(("2023-12", "2024-01"))]
    labels = np.asarray([0 if r["時期"] == "地震前" else 1 for r in class_rows], dtype=np.int64)
    # 同一 ISO 週的日期不拆到訓練與測試兩側，降低相鄰日期造成的資料洩漏。
    week_groups = np.asarray([
        datetime.strptime(str(r["日期"]), "%Y-%m-%d").strftime("%G-%V") for r in class_rows
    ])

    save_time_series(rows, figures / "01_每日有效OD數量時間序列.png")
    save_boxplots(class_rows, figures / "02_地震前後特徵箱型圖.png")
    save_heatmaps(args.dataset, figures / "03_地震前後空間熱圖.png")

    # 輸出震前震後的描述統計，方便報告直接引用差異與效果量。
    summary_rows = []
    for feature in IMPROVED_FEATURES:
        before = np.asarray([float(r[feature]) for r in class_rows if r["時期"] == "地震前"])
        after = np.asarray([float(r[feature]) for r in class_rows if r["時期"] == "地震後"])
        pooled_sd = np.sqrt(((len(before) - 1) * before.var(ddof=1) + (len(after) - 1) * after.var(ddof=1)) / (len(before) + len(after) - 2))
        summary_rows.append({
            "特徵": feature,
            "震前平均": float(before.mean()),
            "震後平均": float(after.mean()),
            "震後減震前": float(after.mean() - before.mean()),
            "變化率百分比": float((after.mean() / before.mean() - 1) * 100) if before.mean() != 0 else np.nan,
            "Cohen_d": float((after.mean() - before.mean()) / pooled_sd) if pooled_sd > 0 else 0.0,
        })
    with (tables / "特徵前後比較.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader(); writer.writerows(summary_rows)

    baseline = cross_validate_dnn(
        matrix(class_rows, BASELINE_FEATURES), labels,
        hidden_sizes=[16], activation="relu", dropout=0.0,
        epochs=args.epochs, seed=args.seed, groups=week_groups,
    )
    improved = cross_validate_dnn(
        matrix(class_rows, IMPROVED_FEATURES), labels,
        hidden_sizes=[32, 16], activation="relu", dropout=0.2,
        epochs=args.epochs, seed=args.seed, groups=week_groups,
    )
    save_confusion(baseline, "第一輪 DNN Baseline 混淆矩陣", figures / "04_baseline混淆矩陣.png")
    save_confusion(improved, "第二輪改良 DNN 混淆矩陣", figures / "05_改良模型混淆矩陣.png")
    save_baseline_error_analysis(
        class_rows, labels, baseline, figures / "09_baseline缺點分析.png"
    )

    # 比較不同深度與 activation；其餘訓練設定保持相同，確保比較公平。
    experiments = [
        ("一層16-ReLU", [16], "relu", 0.0),
        ("兩層32-16-ReLU", [32, 16], "relu", 0.2),
        ("三層64-32-16-ReLU", [64, 32, 16], "relu", 0.2),
        ("兩層32-16-Tanh", [32, 16], "tanh", 0.2),
        ("兩層32-16-LeakyReLU", [32, 16], "leaky_relu", 0.2),
    ]
    experiment_rows = []
    for name, hidden, activation, dropout in experiments:
        result = cross_validate_dnn(
            matrix(class_rows, IMPROVED_FEATURES), labels,
            hidden_sizes=hidden, activation=activation, dropout=dropout,
            epochs=args.epochs, seed=args.seed, groups=week_groups,
        )
        experiment_rows.append({"實驗": name, **result.metrics})

    with (tables / "模型效能比較.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(experiment_rows[0].keys()))
        writer.writeheader(); writer.writerows(experiment_rows)

    with (tables / "主要模型指標.json").open("w", encoding="utf-8") as file:
        json.dump({"baseline": baseline.metrics, "improved": improved.metrics}, file, ensure_ascii=False, indent=2)

    prediction_rows = []
    for row, y, p1, p2 in zip(class_rows, labels, baseline.probabilities, improved.probabilities):
        prediction_rows.append({
            "日期": row["日期"], "實際類別": int(y),
            "Baseline震後機率": float(p1), "改良模型震後機率": float(p2),
        })
    with (tables / "逐日分類結果.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(prediction_rows[0].keys()))
        writer.writeheader(); writer.writerows(prediction_rows)

    # 另存第一輪誤判日期及其輸入特徵，方便報告逐日討論模型缺點。
    error_rows = []
    for row, actual, probability, prediction in zip(
        class_rows, labels, baseline.probabilities, baseline.predictions
    ):
        if actual == prediction:
            continue
        date = datetime.strptime(str(row["日期"]), "%Y-%m-%d")
        error_rows.append({
            "日期": row["日期"],
            "星期": ["週一", "週二", "週三", "週四", "週五", "週六", "週日"][date.weekday()],
            "實際類別": "震後" if actual == 1 else "震前",
            "預測類別": "震後" if prediction == 1 else "震前",
            "預測震後機率": float(probability),
            **{feature: row[feature] for feature in BASELINE_FEATURES},
        })
    with (tables / "baseline誤判日期.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(error_rows[0].keys()))
        writer.writeheader(); writer.writerows(error_rows)

    fig, ax = plt.subplots(figsize=(12, 4.5))
    class_dates = [datetime.strptime(str(r["日期"]), "%Y-%m-%d") for r in class_rows]
    ax.plot(class_dates, baseline.probabilities, marker="o", markersize=3, label="Baseline")
    ax.plot(class_dates, improved.probabilities, marker="o", markersize=3, label="改良模型")
    ax.axhline(0.5, color="black", linestyle="--", linewidth=1, label="分類門檻 0.5")
    ax.axvline(datetime(2024, 1, 1), color="#c9302c", linestyle="--", label="地震日期")
    ax.set(title="逐日預測為震後的機率", xlabel="日期", ylabel="震後機率", ylim=(-0.03, 1.03))
    ax.legend(ncol=2); ax.grid(alpha=0.2)
    fig.tight_layout(); fig.savefig(figures / "08_逐日預測機率.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    names = [r["實驗"] for r in experiment_rows]
    x = np.arange(len(names))
    width = 0.25
    metric_labels = [("Accuracy", "準確率"), ("F1", "F1"), ("ROC_AUC", "ROC AUC")]
    for offset, (metric, label) in zip([-width, 0, width], metric_labels):
        ax.bar(x + offset, [float(r[metric]) for r in experiment_rows], width, label=label)
    ax.set_xticks(x, names, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set(title="第二輪模型架構與 Activation 比較", ylabel="交叉驗證分數")
    ax.legend(); ax.grid(axis="y", alpha=0.2)
    fig.tight_layout(); fig.savefig(figures / "06_模型參數比較.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(labels, baseline.probabilities, name="Baseline", ax=ax)
    RocCurveDisplay.from_predictions(labels, improved.probabilities, name="改良模型", ax=ax)
    ax.set_title("地震前後分類 ROC 曲線")
    fig.tight_layout(); fig.savefig(figures / "07_ROC曲線.png", dpi=180); plt.close(fig)

    print(f"完成：共產生 {len(rows)} 個有效日特徵，分類樣本 {len(class_rows)} 天。")
    print("Baseline：", baseline.metrics)
    print("改良模型：", improved.metrics)


if __name__ == "__main__":
    main()

