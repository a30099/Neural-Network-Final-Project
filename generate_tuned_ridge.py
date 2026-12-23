"""以三段人工缺口選出的稀疏門檻，重新輸出雙側 Ridge 的 58 日預測。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from compare_imputation import two_sided_prediction
from forecast_missing import collect_training_data, nested_sparse_dict, target_dates


def main() -> None:
    parser = argparse.ArgumentParser(description="輸出調整稀疏門檻後的雙側 Ridge 預測")
    parser.add_argument("--dataset", type=Path, default=Path("humob2026-dataset.tsv"))
    parser.add_argument("--output", type=Path, default=Path("output/predictions_202402_202403_v3.tsv"))
    parser.add_argument("--threshold", type=float, default=0.4)
    args = parser.parse_args()

    dates, pairs, targets = collect_training_data(args.dataset)
    wanted = target_dates()
    prediction = two_sided_prediction(dates, targets, wanted,
                                      with_pre=False, threshold=args.threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        for day, row in zip(wanted, prediction):
            file.write(f"{day:%Y%m%d}\t{nested_sparse_dict(row, pairs, 0.0)!r}\n")
    metadata = {
        "模型": "震後雙側 Ridge",
        "輸出門檻": args.threshold,
        "門檻選擇": "三段人工缺口中 0.4 的每日 OD 數量 MAE 最低；評分框 WAPE 也低於舊版 0.9",
        "預測天數": len(wanted),
        "排除日期": ["20240202", "20240305"],
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"已輸出 {len(wanted)} 日：{args.output}")


if __name__ == "__main__":
    main()
