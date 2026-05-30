# scRareGNN 方法设计审阅与修订版 v2

> 版本：review-revised-v2  
> 目标：把原始方法设计整理成更严谨、可实现、可写入论文 Methods 的版本。  
> v2 更新：在上一版修正 TAM/TA-LA 推断、end-to-end 表述、label leakage、inductive 边界、scVI cross-dataset setting、calibration claim 等问题的基础上，新增 **memory bank 冷启动**、**TA-LA full-graph 预计算**、**rare-cell 稀缺下的 5-fold model selection**、**donor/batch effect 图构造风险**、**reproducibility checklist**、以及 **TA-LA 拓扑贡献验证消融**。  
> 结论：整体方向可行，但方法论表述必须保持 two-stage、training-time topology supervision、strict no query-label leakage 的边界。

---

## 0. 审阅结论

### 0.1 总体判断

scRareGNN 的核心想法是成立的：

1. 用 **scVI latent space** 作为低维、去噪、批次相对稳健的 cell representation；
2. 在 latent space 上构建 **cell-cell kNN graph**；
3. 用 **GAT/GNN message passing** 聚合局部邻域信息；
4. 用 **Focal loss + topology-aware adjustment + supervised contrastive learning** 应对 rare cell 的极端类别不均衡。

这个设计可以作为论文方法主线，但原稿建议不要直接使用，需要做以下修正。

---

### 0.2 v2 新增修正摘要

在 review-revised 版本之外，v2 合并以下 6 个实现与实验层面的补充：

| 编号 | 补充点 | 处理方式 |
|---:|---|---|
| 1 | Memory bank 冷启动 | 前若干 epoch 不启用 memory bank，或先 forward-only 填充 queue |
| 2 | Subgraph sampling 与 TA-LA 邻域统计不兼容 | 在 full reference graph 上预计算 topology difficulty，mini-batch 训练时查表 |
| 3 | HLCA validation rare cell 太少 | 用 5-fold stratified CV 做 model selection，query 只最终评估一次 |
| 4 | 多 donor reference 的 batch/donor effect 图偏置 | scVI 使用 `batch_key`，并把 donor-aware graph construction 作为 ablation |
| 5 | Reproducibility 细节 | 固定 kNN tie-breaker、GAT dropout seed、memory-bank 入队顺序、近似 kNN random state |
| 6 | TA-LA 是否真有拓扑贡献 | 增加 TA-LA vs constant adjustment / class-weighted CE 的消融 |

---

## 1. 必须修正的问题

### 1.1 TAM 不能直接用于 inference

原稿写法：

> Inference 时 query 的拓扑由 query 的 k-NN 图给出，margin 自然适应 query 数据分布。

这个表述有问题。原稿中的 TAM 定义使用了：

\[
T_{\text{intra}}(v)=\frac{1}{|\mathcal{N}(v)|}\sum_{u\in \mathcal{N}(v)}\mathbb{1}[y_u=y_v]
\]

\[
T_{\text{inter}}(v)=\frac{1}{|\mathcal{N}(v)|}\sum_{u\in \mathcal{N}(v)}\mathbb{1}[y_u\neq y_v]
\]

这两个量依赖真实标签 \(y_v, y_u\)。在 cross-dataset query inference 中，query 标签不可用，因此不能在推断阶段计算该 margin。

**修正建议**：

- TAM / topology-aware margin 只作为 **training-time supervised loss**；
- inference 阶段只使用：
  \[
  P(y=\text{rare}\mid x)=\text{softmax}(\text{cls\_head}(z'))_{\text{rare}}
  \]
- 如果要在 inference 使用拓扑信号，只能用无监督或半监督统计，例如 density、degree、entropy、prediction consistency、pseudo-label neighborhood ratio，但这应作为额外 ablation，而不是主方法默认流程。

---

### 1.2 原方法不是 full end-to-end

原稿同时写了：

- scVI 作为 feature extractor，不端到端联合训练；
- 对比矩阵中 scRareGNN 是 end-to-end。

二者矛盾。

**修正建议**：

把方法定义为：

> scRareGNN is a two-stage framework. scVI is pretrained and frozen; the GNN and task-specific heads are trained end-to-end on the frozen latent graph.

因此：

- **不是**从 raw counts 到分类 loss 的 full end-to-end；
- **是**GNN stage 内部的 end-to-end；
- 对比表里 “端到端” 应改成 “two-stage / frozen backbone”。

---

### 1.3 TAM / topology-aware loss 不能使用 validation/test 标签

如果在 reference 内部分 train/validation，并且 TAM 计算时使用了 validation 节点标签，就会产生 label leakage。

**修正建议**：

- graph 可以用全部 reference cell 的 feature 构建；
- supervised loss 只在 train mask 上计算；
- TAM 的 neighbor label statistics 只能使用 train-labeled nodes；
- validation labels 只能用于 early stopping / threshold selection；
- test / query labels 只能用于最终评估。

---

### 1.4 “inductive” 表述需要更严谨

原稿写：

> query 构图与 reference 构图独立，这是 inductive GNN。

这基本正确，但还需要限定。GAT 权重确实可以迁移到新图，因此模型层面是 inductive。但是如果在推断时对整个 query graph 做 message passing，那么每个 query cell 的预测使用了其他 query cell 的 feature，这属于 **graph-level batch inference**，不是单细胞独立推断。

建议表述为：

> The trained GNN is inductive with respect to unseen graphs because it does not rely on node IDs or a fixed training graph. During inference, the query kNN graph is constructed using unlabeled query cells, and message passing is performed on this query graph without using query labels.

不要写成：

> 完全 independent single-cell inference。

---

### 1.5 scVI cross-dataset 使用方式需要明确

如果 scVI 只在 reference 上训练，然后直接 encode query，必须满足：

- reference 和 query 使用同一基因集合；
- gene order 完全一致；
- counts layer / normalization 输入一致；
- query 的 batch/platform shift 不至于让 frozen encoder 失效。

更严谨的设置应区分两种：

| 设置 | 是否使用 query labels | 是否使用 query expression 适配模型 | 是否严格 reference-only |
|---|---:|---:|---:|
| Frozen-ref encoder | 否 | 否 | 是 |
| scArches / query adaptation | 否 | 是 | 否，属于 unlabeled transductive adaptation |
| query fine-tuning with labels | 是 | 是 | 否，不公平 baseline |

论文主结果建议使用 **Frozen-ref encoder**；如果加入 query adaptation，必须单独报告。

---

## 2. 修订后的方法设计

## 2.1 架构总览

```text
Gene Expression X_ref ∈ R^(n×g)
        │
        ▼
Stage 1: scVI pretraining on reference counts
        │
        │  freeze encoder after training
        ▼
z0_ref = Encoder_scVI(X_ref) ∈ R^(n×d)
        │
        ▼
Build reference kNN graph G_ref = (V_ref, E_ref)
        │
        │  cosine distance in z0 space
        │  k = 15 by default
        │  symmetrized kNN + self-loops
        ▼
Stage 2: GAT / GNN refinement
        │
        ▼
z'_ref = GNN(z0_ref, G_ref)
        │
        ├── Classification head → logits
        └── Projection head → contrastive embedding
        │
        ▼
Training objective:
L = α L_focal + β L_topology + γ L_supcon
```

---

## 2.2 Stage 1: scVI latent representation

在 reference dataset 上训练 scVI：

\[
z_0 = f_{\phi}^{\text{scVI}}(X)
\]

默认设置：

| 参数 | 默认值 |
|---|---:|
| latent dim \(d\) | 20 |
| epochs | 100 |
| batch size | 128 |
| learning rate | 1e-3 |
| early stopping | enabled |
| input layer | raw counts |

训练完成后冻结 scVI encoder：

\[
\phi \leftarrow \text{frozen}
\]

后续 GNN 训练不回传梯度到 scVI。

**原因**：

- scVI 已经建模 count noise、library size、dropout-like sparsity；
- 冻结 scVI 可以避免监督分类 loss 破坏 latent space 的生成建模结构；
- 对 cross-dataset reference-only setting 更公平。

---

## 2.3 Graph construction

在 scVI latent space 上构建 kNN graph：

\[
E_{ij}=1 \quad \text{if } j\in \text{kNN}(i)
\]

默认：

| 设计项 | 默认值 |
|---|---|
| graph space | scVI latent \(z_0\) |
| distance | cosine |
| k | 15 |
| directedness | symmetrized directed kNN |
| self-loop | yes |
| edge weight | optional |

建议主实验先使用 **unweighted symmetrized kNN graph**。如果使用 Gaussian edge weight，需要确保 GNN layer 实际使用了 edge weight；标准 GATConv 默认并不等价于带权图传播。

可选 Gaussian weight：

\[
w_{ij}=\exp\left(-\frac{1-\cos(z_i,z_j)}{\sigma^2}\right)
\]

但这应作为 graph construction ablation，而不是主方法必需项。

### 2.3.1 Donor / batch effect in graph construction

在 multi-donor reference 中，kNN graph 可能主要连接同 donor 或同 batch 的 cells，而不是生物学上相似的 cells。即使 scVI latent space 已经降低了 batch effect，残留 donor/platform effect 仍可能导致 message passing 在 donor 内传播，削弱跨 donor rare-cell 信号聚合。

建议默认做法：

1. 如果存在明确的 donor、sample、platform 或 batch 字段，scVI 训练时显式传入 `batch_key`；
2. 构图后报告 graph mixing diagnostics，例如同 donor 边比例、跨 donor 边比例、rare-cell 邻域 donor entropy；
3. 不把 donor-aware edge filtering 作为主方法默认项，而作为 graph construction ablation。

可选 ablation：

| 图构造策略 | 目的 | 风险 |
|---|---|---|
| Standard kNN | 默认设置，最少人为约束 | 可能同 donor 连边过多 |
| scVI with `batch_key` | 在 latent space 中缓解 batch/donor effect | batch correction 过强可能消除真实生物差异 |
| Cross-donor kNN preference | 鼓励 rare-cell signal 跨 donor 传播 | 如果 donor 与 disease/condition confounded，可能引入偏差 |
| Same-donor edge down-weighting | 保留所有边但降低同 donor 边权重 | 需要选择额外超参 |

论文中建议写成：

> To control for donor-specific neighborhood bias, we train scVI with donor/sample covariates when available and evaluate donor-aware graph construction as an ablation.

---

## 2.4 Stage 2: GAT refinement

使用 2-layer GAT：

\[
h^{(0)}=z_0
\]

\[
\tilde{h}^{(\ell)}=\text{GAT}^{(\ell)}(h^{(\ell-1)}, E)
\]

\[
h^{(\ell)}=\text{LayerNorm}\left(h^{(\ell-1)} + P_{\ell}\tilde{h}^{(\ell)}\right)
\]

其中 \(P_{\ell}\) 是 projection layer，用于保证 residual connection 的维度一致。

最终：

\[
z'=h^{(2)}
\]

默认参数：

| 参数 | 默认值 |
|---|---:|
| GNN type | GAT |
| layers | 2 |
| hidden dim | 64 |
| heads | 4 |
| dropout | 0.2 |
| activation | ELU |
| residual | yes |
| layer norm | yes |

**注意**：如果 GAT 多头输出维度为 `heads × out_channels`，必须用 projection 映射回 residual 维度，否则 residual 相加不合法。

---

## 2.5 Heads

### Classification head

\[
\text{logits}_i = f_{\text{cls}}(z'_i)
\]

二分类输出：

\[
\text{logits}_i\in \mathbb{R}^2
\]

### Projection head

\[
u_i = f_{\text{proj}}(z'_i)
\]

\[
q_i=\frac{u_i}{\|u_i\|_2}
\]

用于 supervised contrastive loss。

---

# 3. Loss 设计

## 3.1 总目标

\[
\mathcal{L}
=
\alpha \mathcal{L}_{\text{focal}}
+
\beta \mathcal{L}_{\text{topology}}
+
\gamma \mathcal{L}_{\text{supcon}}
\]

默认：

| loss | weight |
|---|---:|
| focal | \(\alpha=1.0\) |
| topology-aware loss | \(\beta=0.5\) |
| supervised contrastive | \(\gamma=0.3\) |

---

## 3.2 Focal loss

针对 rare-vs-common 极端不均衡，使用 binary focal loss：

\[
\mathcal{L}_{\text{focal}}
=
-\frac{1}{N}
\sum_{i=1}^{N}
\alpha_{y_i}(1-p_{t,i})^{\gamma_f}\log(p_{t,i})
\]

其中：

\[
p_{t,i}=
\begin{cases}
p_i, & y_i=1\\
1-p_i, & y_i=0
\end{cases}
\]

\[
\alpha_{y_i}=
\begin{cases}
\alpha_f, & y_i=1\\
1-\alpha_f, & y_i=0
\end{cases}
\]

默认：

| 参数 | 默认值 |
|---|---:|
| \(\alpha_f\) | 0.75 |
| \(\gamma_f\) | 2.0 |

注意区分：

- \(\alpha\)：总 loss 中 focal loss 的权重；
- \(\alpha_f\)：focal loss 内部 rare class 权重。

---

## 3.3 Topology-aware loss

### 3.3.1 建议命名

如果严格复现 ICML 2022 TAM，应命名为：

> Topology-Aware Margin loss, TAM

如果使用原稿中的 intra/inter ratio 简化版，建议不要直接称为 TAM，而称为：

> TAM-inspired topology-aware logit adjustment, TA-LA

下面给出一个可实现的 TA-LA 版本。

---

### 3.3.2 Training-time topology statistics

对训练节点 \(i\)，只使用 train-labeled neighbors 计算：

\[
\mathcal{N}_{\text{train}}(i)
=
\{j \in \mathcal{N}(i): j \in \mathcal{V}_{\text{train}}\}
\]

\[
T_{\text{same}}(i)
=
\frac{
\sum_{j\in \mathcal{N}_{\text{train}}(i)}
\mathbb{1}[y_j=y_i]
}{
|\mathcal{N}_{\text{train}}(i)|+\epsilon
}
\]

\[
T_{\text{diff}}(i)
=
\frac{
\sum_{j\in \mathcal{N}_{\text{train}}(i)}
\mathbb{1}[y_j\neq y_i]
}{
|\mathcal{N}_{\text{train}}(i)|+\epsilon
}
\]

对 rare training node 定义 topology difficulty：

\[
d_i=
\text{clip}
\left(
\log\frac{T_{\text{diff}}(i)+\epsilon}{T_{\text{same}}(i)+\epsilon},
0,
d_{\max}
\right)
\]

当 rare cell 被 common cell 包围时，\(T_{\text{diff}}\) 高、\(T_{\text{same}}\) 低，\(d_i\) 大。

---

### 3.3.3 Logit adjustment

对 rare training node：

\[
\tilde{s}_{i,\text{rare}}
=
s_{i,\text{rare}}
+
\lambda_{\text{topo}} d_i
\]

对 common node 不调整：

\[
\tilde{s}_{i,c}=s_{i,c}
\]

loss：

\[
\mathcal{L}_{\text{topology}}
=
\text{CE}(\tilde{s}_i,y_i)
\]

默认：

| 参数 | 默认值 |
|---|---:|
| \(\lambda_{\text{topo}}\) | 0.5 |
| \(d_{\max}\) | 2.0 |
| \(\epsilon\) | 1e-8 |

这个版本的解释是：

> 对拓扑上更难的 rare nodes，在训练 loss 中给予更强的 rare-class logit compensation，避免模型把 heterophilic rare cells 过度推向 common class。

---

### 3.3.4 Inference

推断阶段不使用 topology-aware adjustment：

\[
P(y_i=\text{rare}\mid x_i)
=
\text{softmax}(s_i)_{\text{rare}}
\]

其中：

\[
s_i=f_{\text{cls}}(z'_i)
\]

如果要使用 topology-aware inference，必须使用不依赖真实标签的统计量，并单独作为 ablation。

---

### 3.3.5 TA-LA 的数学性质与必要消融

当前 TA-LA 形式：

\[
	ilde{s}_{i,	ext{rare}}
=
s_{i,	ext{rare}}+
\lambda_{	ext{topo}}d_i
\]

只调整 rare class logit。它在优化效果上可能接近 **class-asymmetric label smoothing** 或 **sample-dependent class weighting**。因此，论文中不能仅凭公式宣称 topology-aware adjustment 一定提供了独立贡献，必须通过消融验证 \(d_i\) 的拓扑依赖是否真的带来增益。

最小必要对照：

| 对照 | 定义 | 目的 |
|---|---|---|
| No TA-LA | \(\lambda_{	ext{topo}}=0\) | 测试 topology loss 的总体贡献 |
| Constant adjustment | \(d_i=c\)，不依赖图拓扑 | 区分 topology signal 与普通 rare-class bias |
| Class-weighted CE | 只使用类别权重 | 检查 TA-LA 是否只是 class weighting 的替代 |
| Full TA-LA | \(d_i\) 来自 full graph train-neighbor topology | 测试真实拓扑信号贡献 |

判断标准建议：

- 如果 Full TA-LA 比 Constant adjustment / class-weighted CE 的 AUPRC 或 Recall@FDR=0.05 提升稳定超过约 1 个百分点，才能把 TA-LA 作为实质性方法贡献；
- 如果差异不稳定或不显著，应诚实表述为：topology-aware adjustment 在本实验中收益有限，主要增益来自 GNN message passing、focal loss 或 SupCon。

对 batch 内 anchor \(i\)：

\[
\mathcal{L}_{\text{supcon}}
=
-\sum_{i\in B}
\frac{1}{|P(i)|}
\sum_{p\in P(i)}
\log
\frac{
\exp(q_i^\top q_p/\tau)
}{
\sum_{a\in A(i)}
\exp(q_i^\top q_a/\tau)
}
\]

其中：

- \(P(i)\)：与 \(i\) 同类的 positives；
- \(A(i)\)：batch 内其他样本 + memory bank 样本；
- \(q_i\)：L2-normalized projection embedding。

### Rare memory bank

维护 rare embedding queue：

| 设计项 | 默认值 |
|---|---:|
| rare queue size | 256 |
| update | FIFO |
| gradient | detached |
| temperature \(\tau\) | 0.07 |

如果使用 MoCo-style momentum encoder：

\[
\theta_{\text{slow}}
\leftarrow
m\theta_{\text{slow}}+(1-m)\theta
\]

默认：

\[
m=0.999
\]

**实现注意**：

- queue 中的 embedding 必须 `detach`；
- 如果不用 momentum encoder，queue embedding 会 stale，需降低 queue size 或更频繁刷新；
- rare-only queue 主要帮助 rare anchors 获得足够 positives；
- common anchors 不应被过度采样，否则 SupCon 会重新被 majority class 主导。

### Memory bank warm-up

Memory bank 不能从训练第一个 step 就直接作为稳定正样本来源。queue 初始为空或随机初始化时，SupCon loss 会因为 positives 数量不足或 embedding 不可靠而失真。

推荐两种冷启动策略：

| 策略 | 做法 | 推荐程度 |
|---|---|---:|
| Warm-up epochs | 前 5 个 epoch 只使用 batch 内 positives，不启用 memory bank；第 6 个 epoch 起启用 queue | 默认推荐 |
| Forward-only fill | 第 1 个 epoch 只 forward 填充 rare queue，不反传 SupCon；第 2 个 epoch 起正常训练 | 可选 |

默认训练调度：

\[
\mathcal{L}^{(t)}=
lpha\mathcal{L}_{	ext{focal}}+
eta\mathcal{L}_{	ext{topology}}
\quad 	ext{for } t < t_{	ext{warmup}}
\]

\[
\mathcal{L}^{(t)}=
lpha\mathcal{L}_{	ext{focal}}+
eta\mathcal{L}_{	ext{topology}}+
\gamma\mathcal{L}_{	ext{supcon}}
\quad 	ext{for } t \ge t_{	ext{warmup}}
\]

其中默认 \(t_{	ext{warmup}}=5\) epochs。warm-up 期间仍可把 rare embeddings 入队，但不把 queue 作为 contrastive denominator/positive set 使用。

---

# 4. 训练协议

## 4.1 Reference split

对 reference labels 做 stratified split：

| split | 用途 |
|---|---|
| train | supervised training |
| validation | early stopping, threshold selection, calibration |
| test / query | final evaluation only |

要求：

- validation labels 不参与 loss；
- validation labels 不参与 TAM/TA-LA neighbor statistics；
- query labels 不参与训练、阈值选择或 graph adjustment。

### Rare-cell scarcity and model selection

在 HLCA 这类 reference 中，rare cell 数量可能极少。例如如果 reference 只有约 138 个 ionocytes，单次 80/10/10 stratified split 后 validation 中只有约 14 个 rare cells，validation AUPRC 方差会很大，不适合作为唯一 early-stopping 或 hyperparameter-selection 信号。

建议 model selection 使用 **5-fold stratified cross-validation on reference**：

1. 在 reference 内做 5-fold stratified split；
2. 每一折只用该折 train labels 计算 TA-LA topology difficulty；
3. 对每个候选超参报告 mean validation AUPRC，以及必要时的 standard deviation；
4. 选择超参后，在完整 reference training set 上重新训练最终模型；
5. held-out query dataset 只做一次最终评估，不参与 early stopping、threshold selection 或超参选择。

论文写法建议：

> Due to the scarcity of rare cells in the reference data, we used 5-fold stratified cross-validation on the reference set for model selection. Final cross-dataset performance was reported once on the held-out query set without using query labels for training, threshold selection, or calibration.

---

## 4.2 Stage 1: scVI pretraining

```python
scvi.model.SCVI.setup_anndata(
    adata_ref,
    layer="counts",
    batch_key=batch_key_or_none
)

model = scvi.model.SCVI(
    adata_ref,
    n_latent=20
)

model.train(
    max_epochs=100,
    batch_size=128,
    early_stopping=True
)
```

训练后冻结 encoder，并导出 latent：

```python
z0_ref = model.get_latent_representation(adata_ref)
```

---

## 4.3 Stage 2: GNN training

1. 用 \(z_{0,\text{ref}}\) 构建 \(G_{\text{ref}}\)；
2. 用 train mask 训练 GNN + heads；
3. validation AUPRC early stopping；
4. 根据 validation set 选择 operating threshold；
5. 保存：
   - frozen scVI；
   - graph construction config；
   - GNN weights；
   - classification head；
   - projection head；
   - calibration model / threshold。

---

## 4.4 Mini-batch 训练

HLCA 这类大图可使用 neighbor sampling。

建议使用 **balanced seed sampler**，而不是普通 WeightedRandomSampler 直接塞进 NeighborLoader。

伪代码：

```python
rare_idx = torch.where(y_train == 1)[0]
common_idx = torch.where(y_train == 0)[0]

for step in range(num_steps):
    rare_seed = sample_with_replacement(rare_idx, n_rare_seed)
    common_seed = sample_without_or_with_replacement(common_idx, n_common_seed)
    seed_nodes = torch.cat([rare_seed, common_seed])

    batch = neighbor_sample(
        graph=G_ref,
        input_nodes=seed_nodes,
        num_neighbors=[25, 10]
    )

    loss = model.loss(batch)
    loss.backward()
    optimizer.step()
```

默认 batch seed composition：

| 参数 | 默认值 |
|---|---:|
| seed batch size | 1024 |
| rare seed minimum | 32 |
| num_neighbors | [25, 10] |

注意：

- “每个 batch 至少 32 个 rare cell” 需要显式 stratified seed sampling；
- 不能只依赖 WeightedRandomSampler 的期望值；
- 如果 rare cell 总数小于 32，则允许 replacement oversampling。

### Mini-batch training with precomputed TA-LA

NeighborLoader 采样出的 subgraph 只用于 message passing 和计算 seed/batch 节点的 loss。TA-LA difficulty 不应在该 subgraph 上实时估计，而应从 full graph 预计算结果中读取：

```python
# precomputed on full G_ref
node_difficulty = torch.load("topology_difficulty.pt")

# training step
batch_d = node_difficulty[batch.n_id]
loss_topology = tala_loss(logits, batch.y, batch_d)
```

这样保证 topology-aware loss 与 full reference graph 的定义一致，并避免采样噪声污染 topology difficulty。

---

# 5. Cross-dataset 推断协议

## 5.1 Strict reference-only setting

```text
Reference:
    Train scVI on reference counts
    Freeze scVI
    Encode reference cells
    Build reference kNN graph
    Train GNN + heads using reference labels only

Query:
    Align genes to reference
    Encode query cells using frozen scVI
    Build query kNN graph independently
    Run frozen GNN on query graph
    Predict rare probability using classification head
```

数学形式：

\[
z_{0,\text{query}}
=
f_{\phi}^{\text{scVI}}(X_{\text{query}})
\]

\[
G_{\text{query}}
=
\text{kNN}(z_{0,\text{query}})
\]

\[
z'_{\text{query}}
=
\text{GNN}_{\theta}(z_{0,\text{query}},G_{\text{query}})
\]

\[
\hat{p}_{\text{rare}}
=
\text{softmax}(f_{\text{cls}}(z'_{\text{query}}))_{\text{rare}}
\]

不使用：

- query labels；
- query-label-derived TAM statistics；
- query fine-tuning with labels。

---

## 5.2 Optional query adaptation

如果 reference-to-query batch shift 很强，可以增加可选设置：

> scVI/scArches query adaptation using unlabeled query expression.

但必须单独报告：

| Setting | Description |
|---|---|
| Strict ref-only | frozen reference scVI, no query adaptation |
| Ref + unlabeled query adaptation | no query labels, but query expression used for adaptation |
| Query supervised fine-tune | uses query labels, not fair for main comparison |

主论文 claim 建议基于 strict ref-only；adaptation 只能作为 supplementary robustness experiment。

---

# 6. Evaluation protocol

## 6.1 主指标

由于 rare cell detection 是极端不均衡任务，主指标应为：

| 指标 | 用途 |
|---|---|
| AUPRC | primary ranking metric |
| Recall@FDR=0.05 | controlled false discovery setting |
| F1@validation-selected threshold | operating-point metric |
| AUROC | supplementary only |
| ECE / Brier score | probability calibration |

不要只报告 AUROC。极端不均衡下 AUROC 可能过于乐观。

---

## 6.2 Threshold selection

不能在 query/test labels 上选择 threshold。

建议：

1. 在 reference validation set 上选择 threshold；
2. 固定该 threshold；
3. 在 query/test set 上报告 F1、precision、recall、FDR。

或者对每个方法统一报告 threshold-free AUPRC，并额外报告 Recall@FDR=0.05。

---

## 6.3 Calibration

如果论文中声称 “probability calibrated”，需要加入显式 calibration：

- temperature scaling；
- isotonic regression；
- Platt scaling；
- ECE；
- reliability diagram；
- Brier score。

否则不要在方法对比表中给 scRareGNN 标记 “概率校准 ✅”。

---

# 7. Ablation 设计修订

## 7.1 Ablation A: 组件贡献

| 模型 | scVI | GNN | Focal | Topology-aware | SupCon | Memory bank |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| scVI + LR + CE | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ |
| scVI + MLP + Focal | ✅ | ❌ | ✅ | ❌ | ❌ | ❌ |
| GNN + Focal | ✅ | ✅ | ✅ | ❌ | ❌ | ❌ |
| GNN + Focal + TA/TAM | ✅ | ✅ | ✅ | ✅ | ❌ | ❌ |
| GNN + Focal + TA/TAM + SupCon | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ |
| Full scRareGNN | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Full - residual | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Full - LayerNorm | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |

---

## 7.2 Ablation B: GNN backbone

| Backbone | 目的 |
|---|---|
| GCN | simple mean-like propagation baseline |
| GraphSAGE | inductive aggregation baseline |
| GAT | proposed default |
| GATv2 | more flexible attention |
| GIN | expressive message passing baseline |
| Graph Transformer | high-capacity but expensive baseline |

不要提前写 “Graph Transformer 一定最好”。建议写：

> We compare multiple graph backbones to test whether the gain comes from graph message passing in general or from attention-based aggregation specifically.

---

## 7.3 Ablation C: Graph construction

| 维度 | 取值 |
|---|---|
| k | 5 / 10 / 15 / 30 / 50 |
| distance | cosine / Euclidean |
| graph space | scVI z / PCA50 / HVG expression / scANVI z |
| graph type | directed kNN / symmetrized kNN / mutual kNN |
| edge weight | unweighted / Gaussian-weighted |
| self-loop | yes / no |

---

## 7.4 Ablation D: GNN depth and over-smoothing

| Layers | 感受野 |
|---:|---|
| 1 | 1-hop |
| 2 | 2-hop |
| 3 | 3-hop |
| 4 | 4-hop |
| 5 | 5-hop |

同时报告：

- AUPRC；
- Recall@FDR=0.05；
- mean pairwise cosine similarity of node embeddings；
- rare-common embedding separation；
- rare intra-class compactness。

---

## 7.5 Ablation E: Backbone representation

| Representation | Description |
|---|---|
| Raw expression | sparse high-dimensional |
| HVG top 2000 | sparse selected genes |
| PCA-50 | linear low-dimensional |
| scVI z | proposed default |
| scANVI z | semi-supervised latent representation |

---

## 7.6 Ablation F: LoRAS relationship

| 方法 | Feature space | Oversampling |
|---|---|---|
| sc-SynO | gene / latent space | LoRAS |
| scRareVI | scVI z | LoRAS |
| scRareGNN | scVI z + GNN refinement | no explicit oversampling |
| scRareGNN + LoRAS | refined z′ | LoRAS |

建议论文中的谨慎表述：

> GNN message passing can be interpreted as adaptive neighborhood-level signal aggregation, which may reduce the need for explicit synthetic oversampling. Unlike LoRAS, which generates linear synthetic samples, GNN aggregation learns task-dependent nonlinear neighborhood weights.

不要直接写：

> GNN 本身就是过采样。

更严谨的说法是：

> GNN provides an implicit neighborhood aggregation mechanism that partially overlaps with the goal of oversampling but is not equivalent to synthetic sample generation.

---

## 7.7 Ablation G: TA-LA topology signal verification

这组消融专门验证 TA-LA 中的 \(d_i\) 是否真的贡献了 topology-aware signal，而不是仅仅等价于更强的 rare-class prior。

| 模型 | Logit adjustment | 是否依赖拓扑 | 目的 |
|---|---|---:|---|
| GNN + Focal | none | ❌ | base control |
| + class-weighted CE | class-level weight | ❌ | 普通不均衡处理 baseline |
| + constant rare logit shift | \(\lambda d_i = c\) | ❌ | 控制 rare-class bias |
| + random shuffled \(d_i\) | 打乱 topology difficulty | ❌/伪拓扑 | 检查是否只是 distributional regularization |
| + full TA-LA | full-graph train-neighbor \(d_i\) | ✅ | 测试真实拓扑贡献 |

建议报告：

- AUPRC；
- Recall@FDR=0.05；
- rare-cell recall；
- precision at validation-selected threshold；
- 5-fold mean ± std。

结论边界：

- 如果 full TA-LA 没有稳定超过 constant shift 或 class-weighted CE，不应把 TA-LA 作为核心贡献；
- 如果 full TA-LA 有稳定增益，可以把它写为 training-time topology regularizer，而不是 inference-time topology correction。

---

# 8. 对比矩阵修订

## 8.1 方法维度对比

| 方法 | 处理不均衡 | 利用图结构 | 训练范式 | Cross-dataset | Calibration |
|---|---|---:|---|---:|---:|
| sc-SynO | LoRAS oversampling | ❌ | two-stage | ✅/视设置而定 | ❌ |
| scANVI ref-only | generative/semi-supervised latent | ❌ | end-to-end generative | ✅ | 未必 |
| scCAD | anomaly / clustering style | ❌ | query-oriented | ✅ | ❌ |
| scRareVI | LoRAS in scVI latent | ❌ | two-stage | ✅ | optional |
| scRareGNN | Focal + topology-aware + SupCon | ✅ | two-stage, frozen scVI + GNN | ✅ | optional |

注意：

- scANVI 可以建模 batch covariates，因此不要写 “无 batch correction”；
- scRareGNN 只有在做了 temperature scaling / calibration 后才能标记 calibrated；
- cross-dataset fairness 必须说明是否使用 query labels、query expression adaptation。

---

# 9. 修订后的论文叙事

建议主线：

> Rare cell discovery in scRNA-seq is challenging because rare populations are both statistically underrepresented and locally ambiguous in expression space. Existing oversampling-based approaches generate synthetic rare cells but do not explicitly model the cell-cell neighborhood structure. Generative latent-variable models such as scVI provide robust low-dimensional representations, but their downstream classifiers typically ignore graph topology.
>
> We propose scRareGNN, a two-stage framework for rare cell detection. First, a scVI encoder is pretrained on reference data to obtain a denoised latent representation. Second, a kNN graph is constructed in the scVI latent space, and a residual GAT refines each cell representation through local message passing. To address severe class imbalance, scRareGNN combines focal loss, a topology-aware training objective, and supervised contrastive learning with a rare-cell memory bank. The model is trained using reference labels and applied to unseen query datasets by constructing an independent unlabeled query graph, without using query labels.

三个 contribution claim 建议改为：

1. 提出一个基于 frozen scVI latent graph 的 rare cell detection 框架，将 GNN message passing 引入 cross-dataset rare cell detection；
2. 设计 topology-aware training objective 和 rare-cell memory bank，缓解 rare cell 在极端不均衡下的 supervision sparsity；
3. 在 pancreas 和 HLCA cross-dataset benchmarks 上系统评估模型，并通过组件、图构造、GNN 深度和 LoRAS 关系消融验证方法贡献。

不要在实验完成前写 “全面 dominate” 或 “达到 SOTA”。可以写：

> We hypothesize that scRareGNN will improve AUPRC and Recall@FDR over non-graph and oversampling-only baselines.

---

# 10. 推荐最终方法配置

| 模块 | 推荐默认值 |
|---|---|
| scVI latent dim | 20 |
| graph space | scVI latent |
| kNN k | 15 |
| distance | cosine |
| graph type | symmetrized kNN + self-loops |
| GNN | 2-layer residual GAT |
| hidden dim | 64 |
| heads | 4 |
| dropout | 0.2 |
| loss | focal + topology-aware + SupCon |
| focal \(\alpha_f\) | 0.75 |
| focal \(\gamma_f\) | 2.0 |
| topology weight \(\beta\) | 0.5 |
| SupCon weight \(\gamma\) | 0.3 |
| SupCon temperature | 0.07 |
| rare memory bank | 256 |
| memory bank warm-up | 5 epochs |
| topology difficulty | full-graph precomputed, train-label only |
| model selection | 5-fold stratified CV if rare cells are scarce |
| optimizer | AdamW |
| learning rate | 1e-3 |
| weight decay | 1e-4 |
| scheduler | cosine |
| early stopping metric | validation AUPRC |
| primary test metric | AUPRC |
| operating metric | Recall@FDR=0.05 |

---

# 11. 最小可用实现计划

## Phase 1: Baron intra sanity check

目标：

- 先验证模型能稳定训练；
- 检查 loss 是否数值稳定；
- 检查 GNN 是否比 scVI + MLP 有增益。

交付：

```text
scRareGNN/
    model.py
    losses.py
    graph.py
    sampler.py
    trainer.py
    evaluate.py

experiments/
    baron_intra/
        train.py
        config.yaml
        run_ablation.py
```

通过标准：

| 指标 | 目标 |
|---|---:|
| val AUPRC | > scVI + MLP + focal |
| loss | no NaN |
| rare recall | 不塌缩到 0 |
| calibration | 可后处理改善 |

---

## Phase 2: Cross-dataset benchmarks

主实验：

| Benchmark | Reference | Query | Rare cell |
|---|---|---|---|
| Pancreas | Baron | Segerstolpe | gamma |
| HLCA | Nawijn_2021 | Seibold_2020_10Xv3 | Ionocyte |

报告：

- AUPRC；
- Recall@FDR=0.05；
- Precision-recall curve；
- calibration curve；
- rare embedding visualization；
- failure cases。

---

## Phase 3: Ablation

优先级：

1. 组件消融；
2. TA-LA topology signal verification；
3. kNN graph construction；
4. GNN depth；
5. backbone representation；
6. LoRAS relationship；
7. GNN backbone variants；
8. donor/batch-aware graph construction。

---

# 12. Implementation checklist

- [ ] scVI 输入使用 raw counts，不要使用 log-normalized matrix 误传；
- [ ] reference/query gene set 和 gene order 完全一致；
- [ ] scVI encoder frozen 后再训练 GNN；
- [ ] kNN graph 构建只用 expression-derived features，不用 labels；
- [ ] train/val/test mask 明确分离；
- [ ] topology-aware loss 只使用 train labels；
- [ ] inference 不使用 query labels 或 label-derived topology；
- [ ] GAT residual 维度匹配；
- [ ] Neighbor sampling 使用 balanced seed sampler；
- [ ] SupCon memory bank embedding detach；
- [ ] threshold 只在 validation set 选择；
- [ ] test/query 只评估一次，不用来调参；
- [ ] 所有 target numbers 写成 hypothesis/goal，不写成已验证结果；
- [ ] 如果 claim calibration，必须做 calibration 实验。

---

# 13. 可直接放入论文 Methods 的精简版

## Method overview

We propose scRareGNN, a two-stage graph-based framework for rare cell detection in single-cell RNA-seq data. In the first stage, a scVI encoder is trained on reference count data to obtain a denoised low-dimensional latent representation. The scVI encoder is then frozen. In the second stage, we construct a cell-cell kNN graph in the scVI latent space and train a residual graph attention network to refine cell embeddings through local message passing. The refined embeddings are passed to a classification head for rare-cell prediction and to a projection head for supervised contrastive learning.

## Latent graph construction

Given a reference count matrix \(X\), we obtain latent embeddings \(z_0=f_{\phi}^{\text{scVI}}(X)\), where \(f_{\phi}^{\text{scVI}}\) denotes the frozen scVI encoder. A kNN graph \(G=(V,E)\) is constructed in this latent space using cosine distance. Unless otherwise specified, we use \(k=15\), symmetrize the kNN graph, and add self-loops.

## Graph neural network

Let \(h^{(0)}=z_0\). We apply a two-layer residual GAT:

\[
h^{(\ell)}
=
\text{LayerNorm}
\left(
h^{(\ell-1)}+
P_{\ell}\text{GAT}^{(\ell)}(h^{(\ell-1)},E)
\right)
\]

where \(P_{\ell}\) projects the GAT output to the residual dimension. The final graph-refined representation is \(z'=h^{(2)}\).

## Training objective

The model is trained using a weighted combination of focal loss, topology-aware loss, and supervised contrastive loss:

\[
\mathcal{L}
=
\alpha \mathcal{L}_{\text{focal}}
+
\beta \mathcal{L}_{\text{topology}}
+
\gamma \mathcal{L}_{\text{supcon}}
\]

Focal loss addresses severe rare-vs-common imbalance. The topology-aware loss adjusts training logits for rare cells according to local label topology computed only from training-labeled neighbors. Topology statistics are precomputed on the full reference graph and reused during mini-batch training to avoid distortions from subgraph sampling. Supervised contrastive loss encourages rare cells to form compact representations, with a rare-cell memory bank used to mitigate the scarcity of rare positives in mini-batches. The memory bank is enabled only after a warm-up period to avoid unstable contrastive positives during early training.

## Model selection

When rare cells are scarce in the reference data, we use 5-fold stratified cross-validation on the reference set for model selection. In each fold, topology-aware statistics are computed using only training-labeled nodes. After hyperparameter selection, the final model is trained on the reference training data and evaluated once on the held-out query dataset.

## Cross-dataset inference

For an unseen query dataset, we align genes to the reference feature space and encode query cells using the frozen scVI encoder. We then construct an independent kNN graph among unlabeled query cells and apply the trained GNN and classification head to obtain rare-cell probabilities. Query labels are not used during inference.

---

# 14. References

- Song, J., Park, J., & Yang, E. (2022). *TAM: Topology-Aware Margin Loss for Class-Imbalanced Node Classification*. ICML 2022.
- Lopez, R. et al. (2018). *Deep generative modeling for single-cell transcriptomics*. Nature Methods.
- Khosla, P. et al. (2020). *Supervised Contrastive Learning*. NeurIPS.
- Veličković, P. et al. (2018). *Graph Attention Networks*. ICLR.
