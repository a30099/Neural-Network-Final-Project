"""將 2024 年 2～3 月的 58 天 OD 預測結果轉成圖表與摘要表。"""

from __future__ import annotations

import argparse
import ast
import csv
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, PercentFormatter

from src.humob_data import UNKNOWN_GRID, parse_grid


def configure_chinese_font() -> None:
    """設定可顯示繁體中文的常見字型。"""

    plt.rcParams["font.sans-serif"] = [
        "Microsoft JhengHei",
        "Noto Sans CJK TC",
        "Noto Sans TC",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def load_predictions(path: Path) -> list[tuple[datetime, dict[str, dict[str, float]]]]:
    """讀取與原始資料相同格式的預測 TSV。"""

    rows = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                date_text, raw = line.rstrip("\n").split("\t", 1)
                date = datetime.strptime(date_text, "%Y%m%d")
                od = ast.literal_eval(raw)
            except (ValueError, SyntaxError) as exc:
                raise ValueError(f"第 {line_number} 列無法解析") from exc
            rows.append((date, od))
    return rows


def calculate_daily_summary(
    rows: list[tuple[datetime, dict[str, dict[str, float]]]],
) -> list[dict[str, float | str]]:
    """計算每日 OD 數量、集中度、未知格網與評分框比例。"""

    summaries = []
    weekday_names = ["週一", "週二", "週三", "週四", "週五", "週六", "週日"]
    for date, od in rows:
        values = []
        unknown_flow = 0.0
        bbox_flow = 0.0
        for origin, destinations in od.items():
            oy, ox = parse_grid(origin)
            for destination, value in destinations.items():
                value = float(value)
                dy, dx = parse_grid(destination)
                values.append(value)
                if origin == UNKNOWN_GRID or destination == UNKNOWN_GRID:
                    unknown_flow += value
                    continue
                if 30 <= ox <= 70 and 35 <= oy <= 70 and 30 <= dx <= 70 and 35 <= dy <= 70:
                    bbox_flow += value

        array = np.asarray(values, dtype=np.float64)
        total = float(array.sum())
        top_n = min(10, len(array))
        top10 = float(np.partition(array, -top_n)[-top_n:].sum())
        summaries.append(
            {
                "日期": date.strftime("%Y-%m-%d"),
                "月份": date.strftime("%Y-%m"),
                "星期": weekday_names[date.weekday()],
                "有效OD數量": float(len(array)),
                "平均OD人流": float(array.mean()),
                "最大OD人流": float(array.max()),
                "前10大OD占比": top10 / total,
                "未知格網流量比例": unknown_flow / total,
                "評分框內流量比例": bbox_flow / total,
                "每日總量": total,
            }
        )
    return summaries


def write_summary_csv(summaries: list[dict[str, float | str]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)


def save_daily_structure(summaries: list[dict[str, float | str]], output: Path) -> None:
    dates = [datetime.strptime(str(row["日期"]), "%Y-%m-%d") for row in summaries]
    od_counts = [float(row["有效OD數量"]) for row in summaries]
    top10 = [float(row["前10大OD占比"]) for row in summaries]
    bbox = [float(row["評分框內流量比例"]) for row in summaries]

    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    axes[0].plot(dates, od_counts, color="#286090", marker="o", markersize=3)
    axes[0].set_ylabel("有效 OD 數量")
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    axes[1].plot(dates, top10, color="#d9534f", marker="o", markersize=3)
    axes[1].set_ylabel("前 10 大 OD 占比")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1.0))
    axes[2].plot(dates, bbox, color="#5cb85c", marker="o", markersize=3)
    axes[2].set_ylabel("評分框內流量比例")
    axes[2].yaxis.set_major_formatter(PercentFormatter(1.0))
    axes[2].set_xlabel("日期")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.axvline(datetime(2024, 3, 1), color="gray", linestyle="--", linewidth=1)
    fig.suptitle("2024 年 2～3 月預測人流結構")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def monthly_origin_heatmaps(
    rows: list[tuple[datetime, dict[str, dict[str, float]]]],
) -> tuple[np.ndarray, np.ndarray]:
    """計算 2 月與 3 月的平均每日起點人流。"""

    grids = {2: np.zeros((70, 100), dtype=np.float64), 3: np.zeros((70, 100), dtype=np.float64)}
    day_counts = defaultdict(int)
    for date, od in rows:
        day_counts[date.month] += 1
        for origin, destinations in od.items():
            if origin == UNKNOWN_GRID:
                continue
            y, x = parse_grid(origin)
            grids[date.month][y - 1, x - 1] += sum(float(value) for value in destinations.values())
    return grids[2] / day_counts[2], grids[3] / day_counts[3]


def add_evaluation_box(ax: plt.Axes) -> None:
    """在熱圖上標示 x=30～70、y=35～70 的 README 評分框。"""

    rectangle = Rectangle((29, 34), 41, 36, fill=False, edgecolor="white", linewidth=1.5, linestyle="--")
    ax.add_patch(rectangle)


def save_monthly_heatmaps(
    rows: list[tuple[datetime, dict[str, dict[str, float]]]], output: Path
) -> None:
    february, march = monthly_origin_heatmaps(rows)
    difference = march - february
    vmax = max(np.percentile(february, 99), np.percentile(march, 99))
    diff_limit = max(float(np.percentile(np.abs(difference), 99)), 1e-9)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    first = axes[0].imshow(february, origin="lower", cmap="viridis", vmin=0, vmax=vmax)
    axes[1].imshow(march, origin="lower", cmap="viridis", vmin=0, vmax=vmax)
    third = axes[2].imshow(
        difference, origin="lower", cmap="coolwarm", vmin=-diff_limit, vmax=diff_limit
    )
    for ax, title in zip(axes, ["2 月平均", "3 月平均", "3 月－2 月"]):
        ax.set(title=title, xlabel="x 格網", ylabel="y 格網")
        add_evaluation_box(ax)
    fig.colorbar(first, ax=axes[:2], shrink=0.78, label="平均每日起點人流")
    fig.colorbar(third, ax=axes[2], shrink=0.78, label="人流差異")
    fig.suptitle("預測月份的平均每日起點人流（白色虛線為評分框）")
    fig.subplots_adjust(left=0.05, right=0.95, bottom=0.1, top=0.84, wspace=0.25)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def save_weekday_pattern(summaries: list[dict[str, float | str]], output: Path) -> None:
    weekday_names = ["週一", "週二", "週三", "週四", "週五", "週六", "週日"]
    od_groups = [
        [float(row["有效OD數量"]) for row in summaries if row["星期"] == weekday]
        for weekday in weekday_names
    ]
    bbox_groups = [
        [float(row["評分框內流量比例"]) for row in summaries if row["星期"] == weekday]
        for weekday in weekday_names
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].boxplot(od_groups, tick_labels=weekday_names, showmeans=True)
    axes[0].set(title="各星期有效 OD 數量", ylabel="有效 OD 數量")
    axes[1].boxplot(bbox_groups, tick_labels=weekday_names, showmeans=True)
    axes[1].set(title="各星期評分框內流量比例", ylabel="流量比例")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1.0))
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("58 天預測的星期型態")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def top_bbox_pairs(
    rows: list[tuple[datetime, dict[str, dict[str, float]]]], count: int = 8
) -> list[tuple[str, str]]:
    """依 58 天平均值選出評分框內最主要的 OD pair。"""

    totals: dict[tuple[str, str], float] = defaultdict(float)
    for _, od in rows:
        for origin, destinations in od.items():
            if origin == UNKNOWN_GRID:
                continue
            oy, ox = parse_grid(origin)
            if not (30 <= ox <= 70 and 35 <= oy <= 70):
                continue
            for destination, value in destinations.items():
                if destination == UNKNOWN_GRID:
                    continue
                dy, dx = parse_grid(destination)
                if 30 <= dx <= 70 and 35 <= dy <= 70:
                    totals[(origin, destination)] += float(value)
    return [pair for pair, _ in sorted(totals.items(), key=lambda item: item[1], reverse=True)[:count]]


def save_top_pair_series(
    rows: list[tuple[datetime, dict[str, dict[str, float]]]], output: Path
) -> None:
    selected = top_bbox_pairs(rows)
    dates = [date for date, _ in rows]
    fig, ax = plt.subplots(figsize=(13, 6))
    for origin, destination in selected:
        values = [float(od.get(origin, {}).get(destination, 0.0)) for _, od in rows]
        ax.plot(dates, values, linewidth=1.4, label=f"{origin} → {destination}")
    ax.axvline(datetime(2024, 3, 1), color="gray", linestyle="--", linewidth=1)
    ax.set(title="評分框內主要 OD pair 的預測時間變化", xlabel="日期", ylabel="預測人流量")
    ax.legend(ncol=2, fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="視覺化 2024 年 2～3 月 OD 預測")
    parser.add_argument(
        "--predictions", type=Path, default=Path("output/predictions_202402_202403.tsv")
    )
    parser.add_argument("--output", type=Path, default=Path("output/prediction_figures"))
    args = parser.parse_args()

    configure_chinese_font()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = load_predictions(args.predictions)
    summaries = calculate_daily_summary(rows)
    write_summary_csv(summaries, args.output / "58天預測摘要.csv")
    save_daily_structure(summaries, args.output / "01_每日人流結構.png")
    save_monthly_heatmaps(rows, args.output / "02_二三月空間熱圖.png")
    save_weekday_pattern(summaries, args.output / "03_星期型態.png")
    save_top_pair_series(rows, args.output / "04_主要OD時間序列.png")
    print(f"完成：已讀取 {len(rows)} 個預測日，輸出 4 張圖與 1 份摘要表。")


if __name__ == "__main__":
    main()
