# 企业风险仪表盘（CSV → 模型 → 仪表盘）

这个仓库提供一个“开箱即用”的中小企业/企业风险评估流程：

- 读取你的 CSV（例如 `sme_data.csv`）
- 自动清洗 + 特征工程（兼容数值/类别/YES-NO 等字段）
- 训练一个基线风险模型（RandomForest）并保存到 `artifacts/`
- 使用 Streamlit 启动可视化风险仪表盘（上传 CSV 即可评估）

## 1. 数据要求

你的 CSV 至少需要包含：

- 标签列（以下任意一个）：
  - `Financial_Distress`（0/1）
  - 或 `Risk_Level`（Low/Medium/High）

其余列会被自动当作特征（数值列直接用；类别列自动 One-Hot；`YES/NO` 自动映射为 1/0）。

## 2. 在 Colab 运行（推荐）

下面按“最稳、最少踩坑”的方式来：**Colab + GitHub 克隆 + 上传 CSV**。

### 2.1 准备代码（两种方式二选一）

方式 A（推荐）：从 GitHub 克隆（你发布到 GitHub 后用这个）

```bash
!git clone https://github.com/<你的用户名>/<你的仓库名>.git
%cd <你的仓库名>
```

方式 B：直接把本仓库文件上传到 Colab 当前目录

#### 方式 B-1（最推荐）：在电脑上先打包成 ZIP → 上传 → 解压

1) 在你电脑上把整个项目文件夹压缩成 zip

- Windows：右键项目文件夹 → "发送到" → "压缩(zipped)文件夹"
- Mac：右键 → "压缩"

假设你得到文件：`enterprise-risk-dashboard.zip`

2) 在 Colab 上传这个 zip

```python
from google.colab import files
files.upload()  # 选择 enterprise-risk-dashboard.zip
```

3) 解压到 `/content/`

```bash
!unzip -o enterprise-risk-dashboard.zip
!ls
```

4) 进入项目目录（非常关键）

```bash
%cd enterprise-risk-dashboard
!ls
```

确保你能看到 `train.py`、`app.py`、`src/`。

5) 然后按后续步骤安装依赖/训练/启动仪表盘即可。

#### 方式 B-2：放到 Google Drive → Colab 挂载 Drive（适合长期项目）

1) 把整个项目文件夹上传到 Google Drive，例如：

- `MyDrive/enterprise-risk-dashboard/`

2) 在 Colab 挂载 Drive

```python
from google.colab import drive
drive.mount('/content/drive')
```

3) 进入项目目录

```bash
%cd /content/drive/MyDrive/enterprise-risk-dashboard
!ls
```

4) 后续继续安装依赖/训练/启动即可。

注意：Drive 读写会比本地慢一点，但优点是文件不会丢。

### 2.2 安装依赖

```bash
pip install -r requirements.txt
```

### 2.3 上传你的 CSV

把你的数据文件（例如 `sme_data.csv`）上传到 Colab 当前目录（或仓库目录）。

你也可以在 Colab 里用：

```python
from google.colab import files
files.upload()
```

### 2.4 训练模型（生成 artifacts）

```bash
python train.py --csv sme_data.csv
```

训练完成后会生成：

- `artifacts/model.pkl`
- `artifacts/features.json`

### 2.5 启动仪表盘（Streamlit）

```bash
streamlit run app.py
```

Colab 里运行 Streamlit 需要“把 8501 端口映射到公网 URL”。下面给你一个最常用的方案：**localtunnel**。

1) 安装 localtunnel

```bash
!npm -g install localtunnel
```

2) 在一个 cell 启动 Streamlit（保持运行）

```bash
!streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```

3) 新开一个 cell，把 8501 映射出去

```bash
!lt --port 8501
```

它会输出一个 `https://xxxx.loca.lt` 的地址，打开就是你的仪表盘。

如果你更习惯 ngrok，也可以告诉我，我给你对应的最短步骤。

## 3. 发布到 GitHub（上架/开源）

你在本地（Windows/Mac 都一样）按下面做即可。

### 3.1 在 GitHub 新建仓库

到 GitHub：

- New repository
- 仓库名例如：`enterprise-risk-dashboard`
- 选择 Public

### 3.2 在你电脑上把代码推上去

在当前项目目录打开终端（PowerShell / Terminal），依次执行：

```bash
git init
git add .
git commit -m "init: enterprise risk dashboard"
git branch -M main
git remote add origin https://github.com/<你的用户名>/<你的仓库名>.git
git push -u origin main
```

完成后，你的仓库就“上架”成功了。

### 3.3 推荐：不要把数据上传到 GitHub

通常你的 CSV 数据不适合公开（隐私/体积/授权问题）。建议：

- 代码开源
- 数据放在本地/Colab 上传
- 在 README 里说明数据格式和示例

## 4. 本地运行

```bash
pip install -r requirements.txt
python train.py --csv sme_data.csv
streamlit run app.py
```

## 5. 项目结构

- `train.py`：训练入口
- `app.py`：仪表盘入口
- `src/data.py`：读数 + 校验
- `src/features.py`：特征工程
- `src/model.py`：训练/预测封装
- `artifacts/`：训练后自动生成（模型与特征列表）

## 6. 你接下来需要给我的信息（用于更“企业级”的仪表盘）

- 你的 CSV 里**真实的列名列表**（尤其是标签列名）
- 你希望仪表盘展示哪些维度：
  - 财务（资产负债/现金流/利润率）
  - 管理能力（金融素养/风控能力/决策质量）
  - 行业/规模分布

我可以据此把 KPI 卡片、分组对比、Top 风险因素解释做得更贴合你的数据。
