"""同時繪製起點與終點人流熱圖，明確區分 OD 的兩個邊際分布。"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.humob_data import UNKNOWN_GRID, iter_records, parse_grid
from visualize_predictions import add_evaluation_box, configure_chinese_font, load_predictions


def grid_means(
    periods: dict[str, list[tuple[datetime, dict[str, dict[str, float]]]]],
) -> dict[str, dict[str, np.ndarray]]:
    """同時彙總每個起點的流出量與每個終點的流入量。"""

    result: dict[str, dict[str, np.ndarray]] = {}
    for period, records in periods.items():
        origin = np.zeros((70, 100), dtype=float)
        destination = np.zeros((70, 100), dtype=float)
        for _, od in records:
            for origin_grid, destinations in od.items():
                if origin_grid != UNKNOWN_GRID:
                    oy, ox = parse_grid(origin_grid)
                    origin[oy - 1, ox - 1] += sum(float(v) for v in destinations.values())
                for destination_grid, value in destinations.items():
                    if destination_grid != UNKNOWN_GRID:
                        dy, dx = parse_grid(destination_grid)
                        destination[dy - 1, dx - 1] += float(value)
        result[period] = {
            "起點": origin / len(records),
            "終點": destination / len(records),
        }
    return result


def save_pair(
    means: dict[str, dict[str, np.ndarray]],
    keys: tuple[str, str],
    labels: tuple[str, str],
    outputs: dict[str, Path],
    *,
    evaluation_box: bool,
) -> None:
    """起點與終點圖使用相同的絕對值色階及差值色階。"""

    arrays = [means[key][side] for key in keys for side in ("起點", "終點")]
    vmax = max(float(np.percentile(array, 99)) for array in arrays)
    differences = {side: means[keys[1]][side] - means[keys[0]][side]
                   for side in ("起點", "終點")}
    diff_limit = max(float(np.percentile(np.abs(array), 99))
                     for array in differences.values())
    for side, output in outputs.items():
        before, after = means[keys[0]][side], means[keys[1]][side]
        fig, axes = plt.subplots(1, 3, figsize=(17, 5))
        first = axes[0].imshow(before, origin="lower", cmap="viridis", vmin=0, vmax=vmax)
        axes[1].imshow(after, origin="lower", cmap="viridis", vmin=0, vmax=vmax)
        third = axes[2].imshow(differences[side], origin="lower", cmap="coolwarm",
                               vmin=-diff_limit, vmax=diff_limit)
        for ax, title in zip(axes, (labels[0], labels[1], "差異：後期－前期")):
            ax.set(title=title, xlabel="x 格網", ylabel="y 格網")
            if evaluation_box:
                add_evaluation_box(ax)
        fig.colorbar(first, ax=axes[:2], shrink=0.8, label=f"平均每日{side}人流")
        fig.colorbar(third, ax=axes[2], shrink=0.8, label="人流差異")
        fig.suptitle(f"平均每日{side}人流熱圖（起點與終點圖共用色階）")
        fig.subplots_adjust(left=0.05, right=0.95, bottom=0.1, top=0.86, wspace=0.25)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=180)
        plt.close(fig)


def main() -> None:
    configure_chinese_font()
    observed: dict[str, list[tuple[datetime, dict[str, dict[str, float]]]]] = defaultdict(list)
    for record in iter_records(Path("humob2026-dataset.tsv")):
        if record.od is not None:
            key = record.date.strftime("%Y-%m")
            if key in ("2023-12", "2024-01"):
                observed[key].append((record.date, record.od))
    save_pair(
        grid_means(observed), ("2023-12", "2024-01"),
        ("地震前：2023 年 12 月", "地震後：2024 年 1 月"),
        {
            "起點": Path("output/figures/03_地震前後空間熱圖.png"),
            "終點": Path("output/figures/22_地震前後終點空間熱圖.png"),
        },
        evaluation_box=False,
    )

    predictions: dict[str, list[tuple[datetime, dict[str, dict[str, float]]]]] = defaultdict(list)
    for day, od in load_predictions(Path("output/predictions_202402_202403_v3.tsv")):
        predictions[day.strftime("%Y-%m")].append((day, od))
    save_pair(
        grid_means(predictions), ("2024-02", "2024-03"),
        ("2 月預測日平均", "3 月預測日平均"),
        {
            "起點": Path("output/prediction_figures_v3/02_二三月空間熱圖.png"),
            "終點": Path("output/figures/23_補值月份終點空間熱圖.png"),
        },
        evaluation_box=True,
    )
    print("已輸出震前後及補值月份的起點、終點熱圖")


if __name__ == "__main__":
    main()
