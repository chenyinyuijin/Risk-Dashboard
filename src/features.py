from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


YES_NO_MAP = {"YES": 1, "NO": 0, "Yes": 1, "No": 0, "yes": 1, "no": 0, True: 1, False: 0}


def _normalize_risk_level(s: pd.Series) -> pd.Series:
    # Low/Medium/High -> 0/1/2
    mapping = {"Low": 0, "Medium": 1, "High": 2, "low": 0, "medium": 1, "high": 2}
    return s.map(mapping)


@dataclass
class FeatureArtifacts:
    feature_columns: List[str]
    target_col: str


def prepare_target(df: pd.DataFrame, target_col: str) -> Tuple[pd.Series, str]:
    y_raw = df[target_col]

    if target_col == "Financial_Distress":
        y = pd.to_numeric(y_raw, errors="coerce")
        y = y.dropna().astype(int)
        return y, "binary"

    if target_col == "Risk_Level":
        y = _normalize_risk_level(y_raw)
        y = pd.to_numeric(y, errors="coerce").dropna().astype(int)
        return y, "multiclass"

    raise ValueError(f"不支持的标签列: {target_col}")


def build_features(df: pd.DataFrame, target_col: str) -> Tuple[pd.DataFrame, FeatureArtifacts]:
    X = df.drop(columns=[target_col], errors="ignore").copy()

    # 常见 ID 列剔除（避免泄漏/无意义）
    for id_col in ["CompanyID", "ID", "Id", "id"]:
        if id_col in X.columns:
            X = X.drop(columns=[id_col])

    # YES/NO -> 1/0
    for col in X.columns:
        if X[col].dtype == object:
            # 尝试映射 YES/NO
            mapped = X[col].map(YES_NO_MAP)
            # 如果映射后非空比例足够高，则采用
            if mapped.notna().mean() >= 0.8:
                X[col] = mapped.fillna(0).astype(int)

    # 把明显的数值字符串转为数值
    for col in X.columns:
        if X[col].dtype == object:
            converted = pd.to_numeric(X[col], errors="coerce")
            if converted.notna().mean() >= 0.8:
                X[col] = converted

    # 类别列 one-hot
    cat_cols = [c for c in X.columns if X[c].dtype == object]
    X = pd.get_dummies(X, columns=cat_cols, dummy_na=True)

    # 缺失值填充
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            X[col] = X[col].replace([np.inf, -np.inf], np.nan)
            X[col] = X[col].fillna(X[col].median())
        else:
            X[col] = X[col].fillna(0)

    artifacts = FeatureArtifacts(feature_columns=X.columns.tolist(), target_col=target_col)
    return X, artifacts


def align_features(X: pd.DataFrame, feature_columns: List[str]) -> pd.DataFrame:
    # 预测时对齐训练期列
    X2 = X.copy()
    for c in feature_columns:
        if c not in X2.columns:
            X2[c] = 0
    extra = [c for c in X2.columns if c not in feature_columns]
    if extra:
        X2 = X2.drop(columns=extra)
    return X2[feature_columns]
