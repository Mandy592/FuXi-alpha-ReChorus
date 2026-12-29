# FuXi-α 复现与自适应通道门控改进（ReChorus 框架）

机器学习理论期末大作业：在 [ReChorus](https://github.com/THUwangcy/ReChorus) 框架内复现论文
**《FuXi-α: Scaling Recommendation Model with Feature Interaction Enhanced Transformer》**
（Ye & Guo, WWW ’25, arXiv:2502.03036），与框架内同类别序列推荐基线在两个数据集上对比，并在
基线上增加轻量级自适应通道门控 FuXiGate 做消融验证。

> 框架原始说明见 `FRAMEWORK_README.md`。

## 1. 复现内容

### 1.1 基线模型 FuXi-α
官方代码基于 Meta generative-recommenders 的 fbgemm jagged 张量、gin 配置与 DDP；本复现去掉
jagged 转换，在 ReChorus 的 `[B, N, D]` 稠密张量框架内重新实现：

- **自适应多通道注意力（AMS）**：语义（q-k）、相对位置、相对时间三个通道分别对共享 value 加权，
  拼接后经 RMSNorm，再由 u 门控向量逐元素调制。
- **多阶段前馈网络（MFFN）**：Stage 1 残差投影；Stage 2 RMSNorm + Dropout + SwiGLU 双层隐层后残差。
- **相对偏置**：相对位置偏置表 + 对数分桶相对时间偏置表（128 桶）。

模型文件：`src/models/sequential/FuXi.py`

### 1.2 门控扩展 FuXiGate
在三通道注意力输出与前馈网络之间，按历史 token 生成位置/时间/语义三个缩放系数；权重偏置零初始化，
初始等价于恒等映射。文件：`src/models/sequential/FuXiGate.py`，由 `--channel_gate 1/0` 控制。

## 2. 环境依赖

- Python 3.10，PyTorch（CPU 版即可，本实验无 GPU）
- 依赖清单见 `requirements.txt`

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## 3. 数据集

> 数据集文件不入库（体积较大），按下述方式准备后放入对应 `data/<数据集名>/` 目录。

| 数据集 | 来源 | 规模 | 说明 |
|---|---|---|---|
| Grocery_and_Gourmet_Food | ReChorus 官方仓库 data 目录 | 14681 用户 / 8713 物品 / 151254 交互 | TopK 排序，99 负样本 |
| MovieLens_1M | GroupLens 官网 | 5372 用户 / 3120 物品 / 516312 交互 | 5-core 过滤 + 按时间 80/10/10 划分，99 负样本 |

ML-1M 下载 `ratings.dat`（或 `ml-1m.zip`）后，放入 `data/MovieLens_1M/`，运行脚本生成 ReChorus 格式：

```bash
python data/MovieLens_1M/prepare_ml1m_topk.py
```

## 4. 运行方式

在 `src` 目录下执行（`--path ../data/` 指向数据目录）。

### 4.1 基线对比（配置 A）

```bash
# FuXi-α（论文配置：2 层、1 头、dqk/dv=50）
python main.py --model_name FuXi --path ../data/ --dataset Grocery_and_Gourmet_Food \
    --emb_size 50 --num_layers 2 --num_heads 1 --dv 50 --dqk 50 --ffn_multiply 1 \
    --history_max 50 --dropout 0.2 --lr 1e-3 --batch_size 256 --epoch 10 --early_stop 4

# 基线 SASRec
python main.py --model_name SASRec --path ../data/ --dataset Grocery_and_Gourmet_Food \
    --emb_size 64 --num_layers 1 --num_heads 4 --history_max 50 --dropout 0.2 --lr 1e-3

# 基线 GRU4Rec
python main.py --model_name GRU4Rec --path ../data/ --dataset Grocery_and_Gourmet_Food \
    --emb_size 64 --hidden_size 64 --history_max 50 --dropout 0.2 --lr 1e-3
```

数据集换成 `MovieLens_1M` 即可在第二个数据集上重复。统一超参：Adam，学习率 1e-3，l2=0，
负样本数 1，指标 HR@K / NDCG@K（K=10,20）。

### 4.2 门控消融（配置 B，仅 Grocery）

```bash
# FuXiGate 开启门控（--channel_gate 1）；置 0 为同配置对照
python main.py --model_name FuXiGate --channel_gate 1 --path ../data/ \
    --dataset Grocery_and_Gourmet_Food --emb_size 32 --num_layers 2 --num_heads 1 \
    --history_max 20 --dropout 0 --ffn_multiply 2.0 --batch_size 128 --lr 1e-3 \
    --epoch 50 --early_stop 10 --topk 5,10,20,50
```

> 注意：配置 A 与配置 B 的嵌入维度、历史长度、dropout、批大小、轮数与 Top-K 口径不同；消融 ON/OFF
> 为同配置配对对照，两组结果不做横向混比。

## 5. 实验结果

### 5.1 基线对比（测试集）

**Grocery_and_Gourmet_Food**

| 模型 | HR@10 | NDCG@10 | HR@20 | NDCG@20 |
|---|---|---|---|---|
| GRU4Rec | 0.4378 | 0.2539 | 0.5576 | 0.2840 |
| SASRec | 0.4620 | 0.2971 | 0.5709 | 0.3246 |
| FuXi-α | 0.4467 | 0.2644 | 0.5592 | 0.2928 |

**MovieLens_1M**

| 模型 | HR@10 | NDCG@10 | HR@20 | NDCG@20 |
|---|---|---|---|---|
| GRU4Rec | 0.6945 | 0.4395 | 0.8329 | 0.4747 |
| SASRec | 0.7161 | 0.4718 | 0.8421 | 0.5037 |
| FuXi-α | 0.7160 | 0.4639 | 0.8431 | 0.4962 |

### 5.2 门控三种子消融（Grocery，n=3）

| 指标 | OFF 均值±SD | ON 均值±SD | 相对提升 |
|---|---|---|---|
| HR@5 | 0.3322±0.0071 | 0.3381±0.0100 | +1.78% |
| NDCG@5 | 0.2417±0.0111 | 0.2464±0.0093 | +1.96% |
| HR@10 | 0.4228±0.0076 | 0.4283±0.0109 | +1.28% |
| NDCG@10 | 0.2709±0.0113 | 0.2755±0.0095 | +1.70% |
| HR@20 | 0.5372±0.0109 | 0.5418±0.0145 | +0.86% |
| NDCG@20 | 0.2997±0.0121 | 0.3041±0.0105 | +1.48% |
| HR@50 | 0.7525±0.0158 | 0.7633±0.0104 | +1.44% |
| NDCG@50 | 0.3421±0.0131 | 0.3478±0.0098 | +1.66% |

同种子 24 项配对中 19 项提升；参数量 310,608 → 310,806，额外 198 个（+0.064%）。门控呈小幅
正向收益，但存在种子间波动，仅有三种子、一个数据集，不作为统计显著或全面超过强基线的结论。

## 6. 目录结构

```
repo/
├── src/
│   ├── main.py
│   └── models/sequential/
│       ├── FuXi.py        # 基线 FuXi-α 稠密实现
│       └── FuXiGate.py    # 自适应通道门控扩展
├── data/MovieLens_1M/prepare_ml1m_topk.py
├── FRAMEWORK_README.md    # ReChorus 框架原始说明
├── requirements.txt
└── README.md
```

## 7. 参考

- 论文：https://arxiv.org/abs/2502.03036
- 官方代码：https://github.com/USTC-StarTeam/FuXi-alpha
- 框架：https://github.com/THUwangcy/ReChorus

## 附录：代码仓库

仓库地址：https://github.com/Mandy592/FuXi-alpha-ReChorus
