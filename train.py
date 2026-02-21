import argparse
import os
import sys

import pandas as pd


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


from src.data import infer_spec, load_csv
from src.features import build_features, prepare_target
from src.model import train_and_save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="CSV 文件路径，例如 sme_data.csv")
    parser.add_argument("--artifacts", default="artifacts", help="模型输出目录")
    args = parser.parse_args()

    df = load_csv(args.csv)
    spec = infer_spec(df)

    print("数据形状:", df.shape)
    print("标签列:", spec.target_col)

    # 训练并保存
    result = train_and_save(df, target_col=spec.target_col, artifacts_dir=args.artifacts)
    print("\n已保存:")
    print("model:", result.model_path)
    print("features:", result.artifacts_path)
    print("\n关键指标:", result.metrics)

    # 打印一个更易读的 report（复用同一套特征工程，便于你写报告）
    df2 = df.dropna(subset=[spec.target_col]).copy()
    y, _ = prepare_target(df2, spec.target_col)
    df2 = df2.loc[y.index].copy()
    X, _ = build_features(df2, spec.target_col)

    # 这里只做简单展示，严格评估以 train_and_save 内部切分为准
    print("\n特征列数:", X.shape[1])
    print("前 5 列:", X.columns[:5].tolist())


if __name__ == "__main__":
    main()
