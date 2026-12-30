# XSimGCL 复现实验（机器学习理论课 · 期末大作业）

在 **ReChorus 2.0** 框架中复现论文 *XSimGCL: Towards Extremely Simple Graph Contrastive Learning for Recommendation*（Junliang Yu et al., IEEE TKDE 2024, 36(2): 913-926），并与框架内同类别（General Recommenders）基线在框架自带数据集上进行统一对比实验。

- 框架来源：[THUwangcy/ReChorus](https://github.com/THUwangcy/ReChorus)（2.0 主分支）
- 论文官方实现参考：[Coder-Yu/SELFRec](https://github.com/Coder-Yu/SELFRec)
- 本仓库只新增/修改少量文件，框架公共代码保持原样，便于对照复现。

## 1. 目录结构

```
.
├── README.md                       本说明
├── requirements.txt                环境依赖
├── run_experiments.py              一键复现全部实验（main / seed / ablation）
├── src/                            ReChorus 2.0 源码
│   ├── main.py, exp.py             框架入口
│   ├── helpers/  utils/            Reader / Runner / 工具
│   └── models/general/
│       ├── XSimGCL.py              ★ 复现的论文模型（本次新增）
│       └── XSimGCLPlus.py          ★ 度数感知对比加权改进（本次新增）
├── data/                           框架提供的两个 Top-K 数据集
│   ├── Grocery_and_Gourmet_Food/   ReChorus 2.0 主分支内置（Amazon 5-core，留一法划分）
│   └── ml-1m/                     ReChorus1.0 分支内置（MovieLens-1M，留一法划分）
└── results/
    ├── experiments.csv             全部实验指标汇总（脚本自动解析日志得到）
    ├── README.md                   主实验结果表
    └── logs/                       每次运行的完整控制台日志
```

两个数据集均为 ReChorus 官方仓库提供的预处理文件，格式遵循 `data/README.md`：
`train.csv` 为 `user_id\titem_id\ttime`，`dev.csv`/`test.csv` 额外带 99 个采样负例 `neg_items`。

| 数据集 | 用户 | 物品 | 交互 | train / dev / test |
|---|---|---|---|---|
| Grocery_and_Gourmet_Food | 14681 | 8713 | 151254 | 121892 / 14681 / 14681 |
| ml-1m | 6040 | 3706 | 1000209 | 988129 / 6040 / 6040 |

## 2. 环境

实测环境：Windows + Anaconda Python 3.13.5 + PyTorch 2.6.0+cu124 + NVIDIA RTX 4060 Laptop (8 GB)。
框架官方文档建议 Python 3.10 / torch 1.12；本机新版环境已验证可运行。

```bash
pip install -r requirements.txt
cd src
```

若没有 GPU，可加 `--gpu ''` 使用 CPU（框架 LightGCN 的官方实现会把稀疏邻接张量放到 CUDA，
本复现的 XSimGCL 使用 `register_buffer` 管理，CPU/GPU 均可运行）。

## 3. 复现模型实现要点

`src/models/general/XSimGCL.py`（约 170 行，含注释与文档字符串）：

1. **主干**：复用框架 `LightGCNBase.build_adjmat` 构造对称归一化二部图，保证与 LightGCN 基线完全相同的图；L 层 `torch.sparse.mm` 传播 + 层均值读出，内积打分。
2. **噪声增强**：训练时每层聚合后加 `sign(e) * normalize(U(0,1)) * eps`，无图结构丢弃增强。
3. **单次共享前向**：同一个带扰动表示同时用于 BPR 打分与对比损失；评测时关闭扰动。
4. **跨层对比**：末端读出视图 vs 第 `layer_cl` 层视图，按用户/物品分别做 InfoNCE（余弦相似度、批内负例、温度 `tau`）。
5. **联合损失**：`L = GeneralModel.loss(BPR) + cl_rate * (InfoNCE_user + InfoNCE_item)`，L2 由 Adam 的 `l2`(weight_decay) 统一处理。
6. **框架适配**：`BaseRunner.fit` 会打乱候选物品列防止位置泄漏，因此自定义 `XSimGCL.Dataset` 增加不被打乱的 `pos_item` 字段，用批内唯一用户 + 唯一正例物品构造论文定义的对比视图。
7. **稀疏图管理**：以 `persistent=False` 的 buffer 注册，随 `.to(device)` 迁移且不写入 checkpoint。

`src/models/general/XSimGCLPlus.py` 为创新尝试：按节点度数 `w(a)=(deg(a)+1)^(-deg_alpha)` 对 InfoNCE 逐锚点加权，`deg_alpha=0` 时严格退化为原论文模型。

## 4. 运行

单模型（在 `src/` 目录下）：

```bash
python main.py --model_name XSimGCL --dataset Grocery_and_Gourmet_Food --path ../data/ \
  --emb_size 64 --n_layers 3 --layer_cl 1 --cl_rate 0.02 --eps 0.2 --tau 0.15 \
  --lr 1e-3 --l2 1e-6 --batch_size 2048 --epoch 100 --early_stop 10 --random_seed 0 --gpu 0
```

全部实验（在仓库根目录，已完成的实验自动跳过，可中断续跑）：

```bash
python run_experiments.py --group all      # 或 --group main / seed / ablation
```

`run_experiments.py` 调用框架 `main.py`，把每次运行的完整控制台日志写入 `results/logs/<name>.txt`，
并把解析出的 HR/NDCG 指标追加到 `results/experiments.csv`。三组配置：

- `main`：BPRMF、LightGCN、BUIR、XSimGCL、XSimGCLPlus × 2 个数据集（共 10 组）
- `seed`：LightGCN / XSimGCL 在 Grocery 上额外种子 1、2（多种子稳定性）
- `ablation`：λ、ε、τ、l\*、度数加权 α 的逐项消融（Grocery）

统一协议：嵌入维度 64、Adam lr `1e-3`、`l2=1e-6`、每样本 1 个动态负例、早停耐心 10（主指标 NDCG@5，按验证集选最优 checkpoint）；
Grocery 批大小 2048 / 最多 100 轮，ml-1m 批大小 8192 / 最多 60 轮。
XSimGCL 超参在 Grocery 验证集上调得 `n_layers=3, layer_cl=1, cl_rate=0.02, eps=0.2, tau=0.15`
（论文默认 `n_layer=2, lambda=0.2`，差异分析见报告第五部分）。

## 5. 结果

`results/experiments.csv` 为唯一指标来源，`results/README.md` 给出主实验汇总表；
每次运行的原始日志（含每轮 loss、验证集指标、最优轮次、最终测试指标）在 `results/logs/`。
报告中的所有数值均来自这些文件，未做人工估算。

## 6. 引用

```bibtex
@article{yu2024xsimgcl,
  title={XSimGCL: Towards Extremely Simple Graph Contrastive Learning for Recommendation},
  author={Yu, Junliang and Xia, Xin and Chen, Tong and Cui, Lizhen and Hung, Nguyen Quoc Viet and Yin, Hongzhi},
  journal={IEEE Transactions on Knowledge and Data Engineering},
  volume={36}, number={2}, pages={913--926}, year={2024}
}
```
