from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Literal, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from .features import FeatureArtifacts, align_features, build_features, prepare_target


@dataclass
class TrainResult:
    model_path: str
    artifacts_path: str
    task_type: Literal["binary", "multiclass"]
    metrics: Dict[str, float]


def train_and_save(
    df: pd.DataFrame,
    target_col: str,
    artifacts_dir: str = "artifacts",
    random_state: int = 42,
) -> TrainResult:
    os.makedirs(artifacts_dir, exist_ok=True)

    # 丢弃没有标签的行
    df2 = df.dropna(subset=[target_col]).copy()

    y, task_type = prepare_target(df2, target_col)
    df2 = df2.loc[y.index].copy()

    X, feats = build_features(df2, target_col)

    # 分层切分（对二分类/多分类都适用）
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=random_state,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        random_state=random_state,
        class_weight="balanced",
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))

    model_path = os.path.join(artifacts_dir, "model.pkl")
    artifacts_path = os.path.join(artifacts_dir, "features.json")

    joblib.dump(model, model_path)
    with open(artifacts_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "target_col": feats.target_col,
                "task_type": task_type,
                "feature_columns": feats.feature_columns,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    # 训练脚本会打印完整 report，这里只保留关键数值
    metrics = {"accuracy": acc}

    return TrainResult(
        model_path=model_path,
        artifacts_path=artifacts_path,
        task_type=task_type,
        metrics=metrics,
    )


def load_artifacts(artifacts_dir: str = "artifacts") -> Tuple[RandomForestClassifier, Dict]:
    model_path = os.path.join(artifacts_dir, "model.pkl")
    features_path = os.path.join(artifacts_dir, "features.json")

    if not os.path.exists(model_path) or not os.path.exists(features_path):
        raise FileNotFoundError("未找到 artifacts/model.pkl 或 artifacts/features.json，请先运行 train.py")

    model = joblib.load(model_path)
    with open(features_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


def predict_proba_df(
    df: pd.DataFrame,
    model: RandomForestClassifier,
    meta: Dict,
) -> pd.DataFrame:
    target_col = meta.get("target_col")
    feature_columns = meta.get("feature_columns")
    task_type = meta.get("task_type")

    if not feature_columns:
        raise ValueError("features.json 缺少 feature_columns")

    # 构造特征（若数据里带标签列也无妨，会被丢掉）
    X_raw, _ = build_features(df, target_col=target_col) if target_col in df.columns else build_features(df.assign(**{meta["target_col"]: 0}), target_col=meta["target_col"])
    X = align_features(X_raw, feature_columns)

    proba = model.predict_proba(X)

    if task_type == "binary":
        # proba[:, 1] = 预测为 1 的概率
        out = pd.DataFrame({"risk_probability": proba[:, 1]})
    else:
        # 多分类：输出每一类概率 + 最大类
        cols = [f"p_class_{i}" for i in range(proba.shape[1])]
        out = pd.DataFrame(proba, columns=cols)
        out["pred_class"] = np.argmax(proba, axis=1)
        out["risk_probability"] = out[cols].max(axis=1)

    return out
