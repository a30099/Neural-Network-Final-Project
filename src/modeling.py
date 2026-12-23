"""PyTorch DNN 分類模型與交叉驗證工具。"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch import nn


@dataclass
class CVResult:
    """保存交叉驗證的逐日預測與整體指標。"""

    probabilities: np.ndarray
    predictions: np.ndarray
    metrics: dict[str, float]
    confusion: np.ndarray


def set_seed(seed: int) -> None:
    """固定亂數，讓每次實驗可以重現。"""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_activation(name: str) -> nn.Module:
    if name == "relu":
        return nn.ReLU()
    if name == "tanh":
        return nn.Tanh()
    if name == "leaky_relu":
        return nn.LeakyReLU(negative_slope=0.1)
    raise ValueError(f"不支援的 activation：{name}")


class BinaryDNN(nn.Module):
    """適合小樣本表格資料的二元分類 DNN。"""

    def __init__(self, input_size: int, hidden_sizes: list[int], activation: str, dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        previous = input_size
        for width in hidden_sizes:
            layers.extend(
                [
                    nn.Linear(previous, width),
                    make_activation(activation),
                    nn.Dropout(dropout),
                ]
            )
            previous = width
        layers.append(nn.Linear(previous, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs).squeeze(1)


def cross_validate_dnn(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    hidden_sizes: list[int],
    activation: str = "relu",
    dropout: float = 0.0,
    epochs: int = 200,
    learning_rate: float = 0.01,
    folds: int = 5,
    seed: int = 42,
    groups: np.ndarray | None = None,
) -> CVResult:
    """以日期為樣本做交叉驗證，且每一折只用訓練資料估計標準化參數。

    若提供 groups，會將同一週的日期放在同一折，降低相鄰日期資訊洩漏。
    """

    set_seed(seed)
    if groups is None:
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        splits = splitter.split(features, labels)
    else:
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
        splits = splitter.split(features, labels, groups)
    probabilities = np.zeros(len(labels), dtype=np.float64)

    for fold_index, (train_index, test_index) in enumerate(splits):
        scaler = StandardScaler()
        train_x = scaler.fit_transform(features[train_index]).astype(np.float32)
        test_x = scaler.transform(features[test_index]).astype(np.float32)
        train_y = labels[train_index].astype(np.float32)

        # 每一折使用不同但固定的 seed，避免所有折得到完全相同的初始化。
        set_seed(seed + fold_index)
        model = BinaryDNN(features.shape[1], hidden_sizes, activation, dropout)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
        loss_function = nn.BCEWithLogitsLoss()

        x_tensor = torch.from_numpy(train_x)
        y_tensor = torch.from_numpy(train_y)
        model.train()
        for _ in range(epochs):
            optimizer.zero_grad()
            loss = loss_function(model(x_tensor), y_tensor)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(torch.from_numpy(test_x))
            probabilities[test_index] = torch.sigmoid(logits).numpy()

    predictions = (probabilities >= 0.5).astype(np.int64)
    metrics = {
        "Accuracy": accuracy_score(labels, predictions),
        "Precision": precision_score(labels, predictions, zero_division=0),
        "Recall": recall_score(labels, predictions, zero_division=0),
        "F1": f1_score(labels, predictions, zero_division=0),
        "ROC_AUC": roc_auc_score(labels, probabilities),
    }
    return CVResult(
        probabilities=probabilities,
        predictions=predictions,
        metrics=metrics,
        confusion=confusion_matrix(labels, predictions, labels=[0, 1]),
    )

