"""比較震前後與補值月份的有方向跨格網 OD 配對人流。"""

from __future__ import annotations

import csv
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.humob_data import iter_records, parse_grid
from visualize_predictions import configure_chinese_font, load_predictions


def in_box(grid: str) -> bool:
    """判斷格網是否落在評分框；未知格網自然被排除。"""

    y, x = parse_grid(grid)
    return 30 <= x <= 70 and 35 <= y <= 70


def daily_mean_by_pair(
    records: list[tuple[datetime, dict[str, dict[str, float]]]],
) -> dict[tuple[str, str], float]:
    """以期間有效日數為分母，沒有出現的 OD pair 當日計為零。"""

    totals: dict[tuple[str, str], float] = defaultdict(float)
    for _, od in records:
        for origin, destinations in od.items():
            if not in_box(origin):
                continue
            for destination, value in destinations.items():
                # 保留方向；同格移動另由報告中的占比特徵處理。
                if origin != destination and in_box(destination):
                    totals[(origin, destination)] += float(value)
    return {pair: total / len(records) for pair, total in totals.items()}


def save_comparison(
    earlier: dict[tuple[str, str], float],
    later: dict[tuple[str, str], float],
    labels: tuple[str, str],
    title: str,
    output: Path,
    table: Path,
) -> None:
    """選兩期合計人流最高的有方向跨格網 OD 配對，畫並列長條圖。"""

    pairs = sorted(set(earlier) | set(later),
                   key=lambda pair: earlier.get(pair, 0.0) + later.get(pair, 0.0),
                   reverse=True)[:12]
    values_a = [earlier.get(pair, 0.0) for pair in pairs]
    values_b = [later.get(pair, 0.0) for pair in pairs]
    y = np.arange(len(pairs))
    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.barh(y - 0.2, values_a, height=0.38, label=labels[0], color="#286090")
    ax.barh(y + 0.2, values_b, height=0.38, label=labels[1], color="#d05a32")
    ax.set_yticks(y, [f"{origin} → {destination}" for origin, destination in pairs])
    ax.invert_yaxis()
    ax.set(title=title, xlabel="平均每日 OD 人流（原資料正規化單位）")
    ax.grid(axis="x", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)

    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["起點格網", "終點格網", labels[0], labels[1]])
        for pair, a, b in zip(pairs, values_a, values_b):
            writer.writerow([*pair, a, b])


def main() -> None:
    configure_chinese_font()
    observed = [(record.date, record.od) for record in iter_records(Path("humob2026-dataset.tsv"))
                if record.od is not None]
    before = [(day, od) for day, od in observed if day.year == 2023 and day.month == 12]
    after = [(day, od) for day, od in observed if day.year == 2024 and day.month == 1]
    predictions = load_predictions(Path("output/predictions_202402_202403_v3.tsv"))
    february = [(day, od) for day, od in predictions if day.month == 2]
    march = [(day, od) for day, od in predictions if day.month == 3]

    save_comparison(
        daily_mean_by_pair(before), daily_mean_by_pair(after),
        ("2023/12 觀測", "2024/01 觀測"),
        "地震前後：評分框內主要有方向跨格網 OD 配對",
        Path("output/figures/18_震前震後有方向OD比較.png"),
        Path("output/tables/震前震後有方向OD比較.csv"),
    )
    save_comparison(
        daily_mean_by_pair(february), daily_mean_by_pair(march),
        ("2024/02 預測", "2024/03 預測"),
        "補值期間：評分框內主要有方向跨格網 OD 配對",
        Path("output/figures/19_補值月份有方向OD比較.png"),
        Path("output/tables/補值月份有方向OD比較.csv"),
    )
    print(f"已比較 {len(before)} 個震前日、{len(after)} 個震後日、"
          f"{len(february)} 個 2 月預測日及 {len(march)} 個 3 月預測日")


if __name__ == "__main__":
    main()
