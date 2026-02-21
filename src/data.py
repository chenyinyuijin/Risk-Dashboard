from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import pandas as pd


@dataclass
class DatasetSpec:
    target_col: str
    id_col: Optional[str] = None


POSSIBLE_TARGETS = ["Financial_Distress", "Risk_Level"]


def infer_spec(df: pd.DataFrame) -> DatasetSpec:
    for c in POSSIBLE_TARGETS:
        if c in df.columns:
            return DatasetSpec(target_col=c, id_col="CompanyID" if "CompanyID" in df.columns else None)
    raise ValueError(
        "未找到标签列。请确保 CSV 包含 Financial_Distress(0/1) 或 Risk_Level(Low/Medium/High)"
    )


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.shape[0] == 0:
        raise ValueError("CSV 为空")
    return df


def train_test_split_df(
    df: pd.DataFrame,
    target_col: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # 仅做简单 shuffle split（避免额外依赖），分类任务用分层会更好；这里在 model.py 里实现
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    n_test = int(len(df) * test_size)
    if n_test <= 0 or n_test >= len(df):
        raise ValueError("test_size 不合理")
    test_df = df.iloc[:n_test].copy()
    train_df = df.iloc[n_test:].copy()
    return train_df, test_df
