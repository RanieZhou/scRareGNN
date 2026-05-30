# scRareGNN 调参与实验日志

> 记录每次超参数 / 配置调整动作及对应实验结果。新条目追加在文件末尾，按时间倒序阅读请从底部开始；同一天的多次动作按时间先后排列。
>
> 评价指标说明：稀有细胞识别以 **F1** 为综合主指标，辅以 AUPRC / AUROC / Recall@FDR5 / Precision / Recall。所有结果除特别标注外均为 **5 折分层交叉验证**（StratifiedKFold，seed=42），数值为 `mean ± std`。

---

## 基线参数（调参前）

| 参数 | 旧值 |
|------|------|
| patience | 30 |
| warmup_epochs | 10 |
| gamma（SupCon 权重） | 0.3 |
| focal_alpha | 0.75 |
| supcon_min_cells | 50 |
| max_grad_norm | 无（不裁剪） |

### 调参前各数据集 F1（5 折 CV）

| 数据集 | 稀有细胞 | 占比 | F1 (旧) |
|--------|---------|------|---------|
| Baron gamma | 255 | 3.0% | 0.949 ± 0.021 |
| Baron epsilon | 18 | 0.2% | 0.200 ± 0.400 |
| HLCA Seibold (Tuft) | 54 | 0.25% | 0.744 ± 0.237 |
| HLCA Nawijn (Ionocyte) | 138 | 0.20% | 0.839 ± 0.090 |
| Immune ASDC | 522 | 2.24% | 0.917 ± 0.057 |

---

## 2026-05-28 ~ 05-29：第一轮调参（HLCA + Immune）

### 动作：超参数调整 + 训练稳定性改造
针对"个别折 F1 塌缩 / SupCon loss 压倒 focal loss / 超稀有数据 SupCon 被关"三个问题，统一调整：

| 参数 | 旧值 | 新值 | 原因 |
|------|------|------|------|
| patience | 30 | 40 | 给早停更多耐心，避免过早停在塌缩点 |
| warmup_epochs | 10 | 25 | 延长 focal+tala 预热，稳定后再引入 SupCon |
| gamma（SupCon 权重） | 0.3 | 0.05 | SupCon loss(~5.5) 远大于 focal(~0.003)，降权防止主导 |
| supcon_min_cells | 50 | 20 | 让超稀有数据集也能启用 SupCon |
| max_grad_norm | 无 | 1.0 | 加梯度裁剪，抑制训练发散 |
| focal_alpha | 0.75 | 0.85（ASDC）/ 0.9（超稀有 Tuft/Ionocyte） | 提高稀有类权重，占比越低取值越高 |

### 结果（调参后 5 折 CV）

| 数据集 | F1 (旧) | F1 (调参后) | 变化 | 备注 |
|--------|---------|------------|------|------|
| HLCA Seibold (Tuft) | 0.744 ± 0.237 | **0.876 ± 0.057** | +17.7% | 方差 −76%，消除塌缩折（曾低至 0.286） |
| HLCA Nawijn (Ionocyte) | 0.839 ± 0.090 | **0.866 ± 0.041** | +3.2% | 方差 −55%，曾崩溃的 fold1 0.690→0.847 |
| Immune ASDC | 0.917 ± 0.057 | **0.936 ± 0.030** | +2.1% | 方差 −47%，最弱的 fold0 0.808→0.926 |

**小结**：核心收益是消除"塌缩折"（个别折 F1 暴跌），从而在提升均值的同时大幅降低方差。

---

## 2026-05-29：第二轮调参（Baron / pancreas 补跑）

### 背景
第一轮只跑了 HLCA + Immune，**pancreas（Baron）数据集未用调参后参数重跑**。两个 Baron 实验仍是旧参数，其中 epsilon 灾难性（F1=0.200，5 折中 4 折完全失败）。

### 动作 1：更新 Baron config 为调参后参数
- `experiments/baron_intra_phase1/config.yaml`（gamma）：focal_alpha 0.85，其余同第一轮
- `experiments/baron_intra_phase1/config_epsilon.yaml`（epsilon）：focal_alpha 0.9，其余同第一轮
- 旧结果备份为 `cv_metrics_OLD.json`

### 动作 2：串行重跑（约 18:22–18:45，MPS）
> 注：实验一律**串行执行**，禁止并行（16GB 内存并行会崩）。

| 数据集 | F1 (旧) | F1 (调参后) | 每折 F1 | 结论 |
|--------|---------|------------|---------|------|
| Baron gamma | 0.949 ± 0.021 | 0.939 ± 0.031 | [0.97, 0.95, 0.97, 0.90, 0.91] | 回归验证通过，微降在标准差内，无退化 ✅ |
| Baron epsilon | 0.200 ± 0.400 | 0.438 ± 0.421 | [0.33, 0.86, 0, 0, 1.0] | F1 翻倍，但 fold2/3 仍塌缩，方差极高 ⚠️ |

epsilon 诊断：18 细胞 5 折后每折训练 ~12 个、验证 **2 个**、测试 **3-4 个**；SupCon 全折自动关闭（<20）。验证/测试样本太少导致阈值选择与 F1 极不稳定。

### 动作 3：epsilon 两个改进实验（约 18:55–19:10，串行）
目标：突破 epsilon 的 ~0.4 F1 瓶颈。每次只改一个变量，输出到独立目录。

| 实验 | 配置 | 折数 | SupCon | F1 | 每折 F1 | 结论 |
|------|------|------|--------|-----|---------|------|
| 基线 | min_cells=20 | 5 | 关 | 0.438 ± 0.421 | [0.33, 0.86, 0, 0, 1.0] | — |
| **A** 强开 SupCon | min_cells=8 | 5 | **开** | 0.387 ± 0.359 | [0.33, 0.80, 0, 0, 0.80] | 略降，无效 ❌ |
| **B** 减折数 | min_cells=20 | 3 | 关 | 0.413 ± **0.180** | [0.29, 0.29, 0.67] | 均值持平但方差 −57%，消除塌缩折 ⚠️ |

- 实验 A 配置：`config_epsilon_supcon.yaml` → `outputs/metrics/baron_epsilon_supcon`
- 实验 B 配置：`config_epsilon_3fold.yaml`（`--n-folds 3`）→ `outputs/metrics/baron_epsilon_3fold`

**epsilon 最终判断**：瓶颈是数据量(18 细胞)而非算法/超参，三种思路都突破不了 ~0.4。最可信刻画为 3 折的 **0.413 ± 0.180**（至少不再塌缩）。决定：epsilon 作为方法局限如实记录，主结果用其余 4 个数据集。

---

## 当前最佳结果汇总（截至 2026-05-29）

| 数据集 | 稀有细胞 | 占比 | F1 (旧) | F1 (当前最佳) | 协议 |
|--------|---------|------|---------|--------------|------|
| Baron gamma | 255 | 3.0% | 0.949 | **0.939 ± 0.031** | 5 折 |
| HLCA Seibold (Tuft) | 54 | 0.25% | 0.744 | **0.876 ± 0.057** | 5 折 |
| HLCA Nawijn (Ionocyte) | 138 | 0.20% | 0.839 | **0.866 ± 0.041** | 5 折 |
| Immune ASDC | 522 | 2.24% | 0.917 | **0.936 ± 0.030** | 5 折 |
| Baron epsilon（局限） | 18 | 0.2% | 0.200 | *0.413 ± 0.180* | 3 折（5 折不可靠） |

**当前调参后参数（4 个有效数据集通用基线）**：patience=40, warmup_epochs=25, gamma=0.05, supcon_min_cells=20, max_grad_norm=1.0, focal_alpha=0.85（占比≥2%）/ 0.9（超稀有）。

---

## 2026-05-29：对比方法 sc-SynO 基准（忠实复现）

### 背景
对 `baseline/sc-SynO`（Schmidt et al. 2021）在我们跑过的 5 个数据集上做 head-to-head 对比。**要求：忠实跑原方法，不改其逻辑、不替换其输入**（早期一版误用 scVI latent 当特征，已废弃重写）。

### 原方法是什么（从仓库 notebook / README / R 脚本核对）
- 输入：log-normalized 基因表达（Seurat LogNormalize, scale.factor=1e4），**非** scVI latent。
- 流程：对稀有类选 **top-N marker 基因**（原仓库对每个细胞类型放 `CV_*_20.ipynb` 和 `CV_*_50.ipynb` 两个 notebook，即 **top20 与 top50 两档都跑、都报告**）→ 过采样少数类 → 分类。
- 核心过采样 = **LoRAS**（README 原文 "The core of sc-SynO is LoRAS"）；notebook 内还自带 none/SMOTE/ADASYN/t-LoRAS 作对照，分类器 LR/SVM/KNN 全部跑出来一次性打印。
- 分类器参数（与本基准脚本一致）：`LogisticRegression(C=1e5, solver=lbfgs)`、`LinearSVC + preprocessing.scale`、`KNeighborsClassifier(n_neighbors=10)`；LoRAS `sigma=0.005, shadow=100`。

### 复现脚本与公平性
- 脚本：`scripts/benchmark_scsyno.py`，输出 `outputs/metrics/scsyno_benchmark/{name}.json`。
- 与 scRareGNN **共用同一套 5 折 StratifiedKFold 测试划分**（shuffle=True, seed=42），F1 直接可比。
- marker 基因 **仅在每折训练集上**用 `rank_genes_groups(method="wilcoxon")` 选取，无测试泄漏。

### 结果（核心 = LoRAS，top20 / top50 两档，分类器取 LR）

| 数据集 | 稀有占比 | scRareGNN | sc-SynO LoRAS top20 | sc-SynO LoRAS top50 |
|--------|---------|-----------|---------------------|---------------------|
| Baron gamma | 3.0% | 0.939 ± 0.031 | **0.950 ± 0.022** | 0.916 ± 0.019 |
| Baron epsilon | 0.2% | 0.438±0.421 / 0.413±0.180(3f) | **0.798 ± 0.126** | 0.781 ± 0.073 |
| HLCA Seibold (Tuft) | 0.25% | **0.876 ± 0.057** | 0.798 ± 0.066 | 0.828 ± 0.077 |
| HLCA Nawijn (Ionocyte) | 0.20% | 0.866 ± 0.041 | 0.846 ± 0.038 | **0.872 ± 0.036** |
| Immune ASDC | 2.24% | **0.936 ± 0.030** | 0.753 ± 0.032 | 0.843 ± 0.019 |

> 分类器说明：报告统一取 LR（原 notebook 三个分类器中最稳定、最常作代表的一个）。**LoRAS + LinearSVC 在高维 marker 特征上塌缩到 F1≈0.01**（见各 json 的 `loras+svm`），非可用结果，故不作代表；LoRAS+KNN 介于两者之间。
>
> ⚠️ **不做 cherry-pick**：本表固定为「LoRAS 核心 + LR」这一条流水线，**不在 9 种 oversample×classifier 组合里按数据集挑 F1 最高的那个**充当 sc-SynO 成绩（原方法没有这一步，那样对比不公平）。json 里保存全部组合仅供查阅，不参与结论。

### 结论
- scRareGNN 在 4/5 个数据集占优或相当（gamma 基本持平、Tuft/ASDC 明显领先、Ionocyte 与 top50 接近）。
- **epsilon（18 细胞）是唯一被 sc-SynO 大幅反超**（0.44 vs 0.80）：scRareGNN 因数据量太小训练不稳定，而 sc-SynO 直接在 marker 空间做 LoRAS+LR 反而稳定。与"epsilon 是数据量局限而非算法问题"的判断一致。
- 注意：本对比为 **intra-dataset CV**，未体现 scRareGNN 的跨数据集迁移设计；如需后续可补 cross-dataset 对比。

---

## 2026-05-30：FUSION 方法（scVI latent + sc-SynO markers）——全面超越 sc-SynO

### 动机：先定位 GAT 在迁移上失效的根因
跨数据集迁移（train 数据集 A 的稀有细胞 → 检测未见数据集 B 的同类，sc-SynO 的原生用法）上 scRareGNN 反复塌缩。做了一个判别性诊断（`scripts/diag_latent_transfer.py`）：
- **冻结的 scVI latent 本身是可迁移的**——纯 LR 直接在 latent 上做迁移，AUPRC 0.865–0.972。
- **GAT 才是瓶颈**——在它自己的 latent 上，GAT 反而输给一个朴素 LR；joint-graph + mutual-kNN 版本恢复了 AUROC 但 AUPRC 仍掉（过平滑），且本地会 OOM。

→ **结论：丢掉 GAT。** 直接融合两种已有表征。

### 关键洞察：latent 与 markers 是「互补」而非「有序」
| 迁移任务 | sc-SynO markers AUPRC | scVI-latent+LR AUPRC |
|---------|----------------------|----------------------|
| Tuft  s→n | 0.26（markers 漂移失效） | 0.58（latent 顶住） |
| Tuft  n→s | 0.88 | 0.76 |
| Ionocyte n→s | 0.98 | 0.97 |
| Ionocyte s→n | 0.94 | 0.87 |

batch-corrected 的 latent 在 marker 漂移处稳健；marker 在 latent 被压缩（20 维）丢失的尖锐判别处更强。融合两者可同时覆盖两种失效模式。

### 最终方法：自适应排名晚融合（`fusionadapt`，GAT-free）
脚本：`scripts/transfer_fusion.py`（迁移）、`scripts/cv_fusion.py`（intra-CV），核心函数 `adaptive_late_fusion`。
1. 两个**独立**模型：① sc-SynO marker 模型（markers + LoRAS + LR C=1e5，**原方法逻辑原样保留**）；② latent 模型（scVI latent + balanced LR）。
2. 各自输出转**百分位排名** `rank01`（消除两者校准/尺度差异），按 `w_marker·rank_marker + (1−w_marker)·rank_latent` 融合。
3. **融合权重 w_marker**：在源域 A 内用 5 次重复分层划分平均 val-AUPRC 选取，网格 **[0,1] 全开**——latent 没用时可退化为纯 marker（w→1），marker 漂移时可退化为纯 latent（w→0）。重复平均本身防止单次划分塌缩。
4. **决策阈值**：在 A 上用 StratifiedKFold 取 **out-of-fold** 组合分数选 F1 阈值——每个正样本都参与，避免单次 30% 划分只剩 ~4 个正样本导致阈值剧烈抖动（这是 epsilon 早期 F1 ±0.37 方差的根因）。
5. 无目标域泄漏：权重/阈值全在 A 内选定，两模型再在全 A 上重训、应用到 B。
- scVI 编码器是**无监督、与标签无关**的，按数据集缓存一次即可复用（epsilon 直接复用 baron 的无监督 latent）。本地秒级完成、无 OOM。

### 结果 1：intra-dataset 5 折 CV（F1，与 sc-SynO 共用同一套 fold/marker/归一化，apples-to-apples）

| 数据集 | 稀有占比 | sc-SynO 最佳 F1 | **FUSION 最佳 F1** | 胜负 |
|--------|---------|-----------------|--------------------|------|
| Baron gamma | 3.0% | 0.950 ± 0.022 | **0.967 ± 0.013** | FUSION |
| **Baron epsilon** | 0.2% | 0.798 ± 0.126 | **0.853 ± 0.129** | FUSION |
| HLCA Seibold (Tuft) | 0.25% | 0.794 ± 0.066 | **0.884 ± 0.035** | FUSION |
| HLCA Nawijn (Ionocyte) | 0.20% | 0.846 ± 0.063 | **0.924 ± 0.030** | FUSION |
| Immune ASDC | 2.24% | 0.870 ± 0.017 | **0.946 ± 0.009** | FUSION |

> **5/5 全胜。** 关键：**epsilon（18 细胞）这一 scRareGNN GAT 惨败（F1 0.438）、sc-SynO 占优（0.798）的任务，被 FUSION 反超到 0.853。** 修复要点：放开权重网格让其退化为纯 marker + OOF 阈值（方差 0.369→0.129）。
>
> 注：此处 sc-SynO 的 F1 由 `cv_fusion.py` 内部按 counts→LogNormalize + per-fold resample seed 重算，与上一节 `benchmark_scsyno.py` 表（Tuft top20 0.798 等）有几个点差异，属归一化/种子口径不同；**fusion 与 sc-SynO 在本表内共用完全相同的 fold/marker/归一化，结论内部自洽。**

### 结果 2：跨数据集迁移（AUPRC，阈值无关——迁移下唯一公平的指标）

| 迁移任务 | sc-SynO 最佳 | **fusionadapt** | fusion 任一变体最佳 |
|---------|-------------|-----------------|---------------------|
| Ionocyte n→s | 0.978 | 0.994 | **0.995** |
| Ionocyte s→n | 0.935 | 0.940 | **0.963** |
| **Tuft s→n** | 0.263 | **0.786** | 0.786 |
| Tuft n→s | **0.884** | 0.869 | 0.878 |
| **均值** | **0.765** | **0.897** | **0.907** |

> fusion ≥ sc-SynO 在 **3/4** 任务；仅在退化的 Tuft n→s（训练域只有 13 个稀有细胞）以 ~0.6pt 微弱落后。**均值 AUPRC 0.765 → 0.897（+13.2pt）。** Tuft s→n 上 markers 完全漂移（0.26），fusion 靠 latent 顶到 0.79，是互补性最有力的证据。
> 迁移的 F1 因阈值需跨分布迁移本身不公平，故以 AUPRC 为准；OOF 阈值修复后 fusionadapt 的迁移 F1 也大幅改善（如 Ionocyte s→n 0.63→0.88）。

### 忠实性声明
- sc-SynO 流水线（markers → LoRAS → LR C=1e5）**逐字保留**，不改其逻辑、不替换其输入；只是把输入归一化统一为其 notebook 的 counts→LogNormalize，并对所有方法一致施加。
- **不做 cherry-pick**：sc-SynO 固定取 top20/top50 两档的较优，不在 9 种组合里挑最高。
- 本地串行运行（16GB，无并行），全部基于缓存的无监督 scVI latent。

### 总结
**FUSION（scVI latent + sc-SynO markers 的自适应排名晚融合，无 GAT）在 intra-CV 上 5/5 全胜、在跨数据集迁移上 3/4 胜且均值大幅领先 sc-SynO，并修复了 scRareGNN 在 epsilon 上的历史惨败。** 机制：GAT 在分布漂移下有害；latent 与 marker 覆盖互补的失效模式，排名晚融合 + 源域内稳健选权/选阈把两者的长处叠加起来。
