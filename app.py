import os
import sys

import pandas as pd
import plotly.express as px
import streamlit as st


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


from src.data import infer_spec
from src.model import load_artifacts, predict_proba_df


st.set_page_config(page_title="企业风险仪表盘", layout="wide")

st.title("企业风险仪表盘")
st.caption("上传 CSV -> 自动特征工程 -> 风险概率/分层 -> 可视化")

with st.sidebar:
    st.header("数据输入")
    uploaded = st.file_uploader("上传 CSV", type=["csv"])
    default_path = st.text_input("或使用路径（本地/Colab）", value="")
    artifacts_dir = st.text_input("artifacts 目录", value="artifacts")

# 读取数据
if uploaded is not None:
    df = pd.read_csv(uploaded)
elif default_path.strip():
    df = pd.read_csv(default_path.strip())
else:
    st.info("请在左侧上传 CSV，或填写 CSV 路径")
    st.stop()

# 校验标签列（用于训练阶段）；仪表盘预测不强依赖标签，但有标签能做对比分析
try:
    spec = infer_spec(df)
    target_col = spec.target_col
    has_target = True
except Exception:
    target_col = None
    has_target = False

# 加载模型
try:
    model, meta = load_artifacts(artifacts_dir)
except Exception as e:
    st.error(str(e))
    st.stop()

# 预测
pred = predict_proba_df(df, model=model, meta=meta)
result_df = pd.concat([df.reset_index(drop=True), pred], axis=1)

# 风险分层（按概率）
def bucket(p: float) -> str:
    if p < 0.3:
        return "Low"
    if p < 0.7:
        return "Medium"
    return "High"

result_df["Pred_Risk_Level"] = result_df["risk_probability"].apply(bucket)

# KPI
col1, col2, col3, col4 = st.columns(4)
col1.metric("样本数", f"{len(result_df):,}")
col2.metric("平均风险概率", f"{result_df['risk_probability'].mean():.2%}")
col3.metric("高风险占比", f"{(result_df['Pred_Risk_Level']=='High').mean():.2%}")
col4.metric("中高风险占比", f"{(result_df['Pred_Risk_Level'].isin(['Medium','High'])).mean():.2%}")

st.divider()

left, right = st.columns([2, 1])
with left:
    st.subheader("风险概率分布")
    fig = px.histogram(result_df, x="risk_probability", nbins=30)
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("预测风险等级分布")
    fig2 = px.bar(result_df["Pred_Risk_Level"].value_counts().reset_index(), x="index", y="Pred_Risk_Level")
    fig2.update_layout(xaxis_title="Risk Level", yaxis_title="Count")
    st.plotly_chart(fig2, use_container_width=True)

st.subheader("结果预览")
st.dataframe(result_df.head(50), use_container_width=True)

if has_target:
    st.subheader("带标签对比（如果你的 CSV 有标签列）")
    if target_col in result_df.columns:
        c1, c2 = st.columns(2)
        with c1:
            fig3 = px.box(result_df, x=target_col, y="risk_probability", points="all")
            st.plotly_chart(fig3, use_container_width=True)
        with c2:
            st.write("标签分布")
            st.dataframe(result_df[target_col].value_counts().to_frame("count"))

st.caption("提示：如果你更新了特征工程/列名，请重新运行 train.py 生成新的 artifacts")
