# Mathematical & Empirical Analysis of KV-Cache Compression in Causal Transformers: MHA vs. MQA vs. GQA vs. DeepSeek-V2 MLA

**Author**: Mouhamadou Aliou Ba (`Alioukun221`)

---

## 1. Abstract

Autoregressive inference in decoder-only Transformers is fundamentally **memory-bandwidth bound**: at each decoding step $t$, generating a single token requires reading the entire historical Key-Value (KV) cache of length $t$ from high-bandwidth memory (HBM) into on-chip SRAM. We implement a modern Pre-Norm Causal Transformer Language Model (**RMSNorm**, **RoPE**, **SwiGLU**) entirely from tensor primitives and conduct an analytical and empirical comparison of four attention mechanisms:

1. **Multi-Head Attention (MHA)** — Vaswani et al. (2017)
2. **Multi-Query Attention (MQA)** — Shazeer (2019)
3. **Grouped-Query Attention (GQA)** — Ainslie et al. (2023)
4. **Multi-Head Latent Attention (MLA)** — DeepSeek-AI (2024, *DeepSeek-V2*)

We prove and unit-test the **Bilinear Matrix Absorption Theorem** enabling MLA to decode directly over compressed latent states without materializing full KV heads, demonstrate why **Decoupled RoPE** is algebraically mandatory for matrix absorption, and benchmark KV-cache memory scaling, FLOPs, and Roofline arithmetic intensity across context lengths $L \in [256, 4096]$.

---

## 2. Backbone Mathematical Formulation

Consider a causal decoder stack of $N$ layers operating on hidden representations $X \in \mathbb{R}^{L \times d_{\text{model}}}$. Each decoder block follows the Pre-Norm residual structure:
$$H^{(\ell)} = X^{(\ell-1)} + \operatorname{Attention}\!\left(\operatorname{RMSNorm}_1\!\left(X^{(\ell-1)}\right)\right), \qquad X^{(\ell)} = H^{(\ell)} + \operatorname{SwiGLU}\!\left(\operatorname{RMSNorm}_2\!\left(H^{(\ell)}\right)\right)$$

### 2.1 Root Mean Square Layer Normalization (RMSNorm)

Given $x \in \mathbb{R}^d$ and learnable gain $\gamma \in \mathbb{R}^d$ (Zhang & Sennrich, 2019):
$$\operatorname{RMS}(x) = \sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}, \qquad \operatorname{RMSNorm}(x) = \frac{x}{\operatorname{RMS}(x)} \odot \gamma$$
Up to $\epsilon > 0$, $\operatorname{RMSNorm}$ is positively 0-homogeneous: $\operatorname{RMSNorm}(\alpha x) = \operatorname{RMSNorm}(x)$ for all $\alpha > 0$. In mixed-precision (`FP16` / `BF16`) training, second-moment accumulation and gain scaling are evaluated in `FP32` to prevent square overflow.

### 2.2 SwiGLU Feed-Forward Network & Iso-Parameter Scaling

Using $\operatorname{SiLU}(z) = z \cdot \sigma(z)$ (Shazeer, 2020):
$$\operatorname{SwiGLU}(x) = \big(\operatorname{SiLU}(x W_g) \odot (x W_u)\big) W_d, \qquad W_g, W_u \in \mathbb{R}^{d_{\text{model}} \times d_{ff}}, \quad W_d \in \mathbb{R}^{d_{ff} \times d_{\text{model}}}$$
A classical two-matrix FFN with hidden width $4 d_{\text{model}}$ requires $8 d_{\text{model}}^2$ parameters. Since SwiGLU introduces three matrices ($3 d_{\text{model}} d_{ff}$ parameters), setting:
$$d_{ff} = \left\lceil \frac{8}{3} d_{\text{model}} \right\rceil_{64}$$
preserves parameter and MAC parity while aligning GEMM dimensions to 64-element Tensor Core tiles.

### 2.3 Rotary Positional Embeddings (RoPE) as an $SO(d)$ Group Homomorphism

For even head dimension $d_h$, partition $\mathbb{R}^{d_h} \cong \bigoplus_{i=0}^{d_h/2 - 1} \mathbb{R}^2$ with inverse frequencies $\theta_i = \Theta^{-2i / d_h}$ ($\Theta = 10000$). At token index $m \in \mathbb{N}$, define the block-diagonal orthogonal operator $R_{\Theta, m}^{d_h} \in SO(d_h)$:
$$R_{\Theta, m}^{d_h} = \operatorname{diag}_{i=0}^{d_h/2 - 1} \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix}$$
Because $m \mapsto R_{\Theta, m}^{d_h}$ is a group homomorphism $(\mathbb{Z}, +) \to SO(d_h)$:
1. **Isometry**: $\|R_{\Theta, m}^{d_h} q\|_2 = \|q\|_2$.
2. **Relative-Position Invariance**:
   $$\big\langle R_{\Theta, m}^{d_h} q, R_{\Theta, n}^{d_h} k \big\rangle = q^\top \!\left(R_{\Theta, m}^{d_h}\right)^{\!\top} R_{\Theta, n}^{d_h} k = q^\top R_{\Theta, n - m}^{d_h} k = \big\langle R_{\Theta, m - n}^{d_h} q, k \big\rangle$$

---

## 3. Attention Mechanisms & The MLA Matrix Absorption Theorem

### 3.1 From MHA to GQA and MQA

Let $n_h$ denote the number of query heads of dimension $d_h$, and $n_{kv} \mid n_h$ denote the number of Key-Value heads shared across groups of size $g = n_h / n_{kv}$:
- **MHA** ($n_{kv} = n_h, g = 1$): maximal KV capacity, maximal cache footprint $2 n_h d_h$ scalars/token/layer.
- **GQA** ($1 < n_{kv} < n_h, g = n_h / n_{kv}$): reduces KV-cache by factor $g$ while retaining $n_{kv}$ distinct KV subspaces.
- **MQA** ($n_{kv} = 1, g = n_h$): reduces KV-cache by factor $n_h$, at the cost of collapsing all heads onto a single rank-$d_h$ KV subspace.

### 3.2 DeepSeek-V2 Multi-Head Latent Attention (MLA)

Instead of tying heads explicitly, MLA projects $x_t \in \mathbb{R}^{d_{\text{model}}}$ into a joint low-rank latent vector $c_t^{KV} \in \mathbb{R}^{d_c}$ ($d_c \ll 2 n_h d_h$):
$$c_t^{KV} = \operatorname{RMSNorm}_{KV}\!\left(x_t W^{DKV}\right) \in \mathbb{R}^{d_c}, \qquad k_{t,i}^C = c_t^{KV} W_i^{UK} \in \mathbb{R}^{d_h}, \qquad v_{t,i}^C = c_t^{KV} W_i^{UV} \in \mathbb{R}^{d_h}$$
with optional query compression $c_t^Q = \operatorname{RMSNorm}_Q(x_t W^{DQ}) \in \mathbb{R}^{d_c^Q}$ and $q_{t,i}^C = c_t^Q W_i^{UQ} \in \mathbb{R}^{d_h}$.

#### Why Naive RoPE Breaks Matrix Absorption (Algebraic Obstruction)
Suppose RoPE were applied directly to $q_{t,i}^C$ and $k_{s,i}^C$:
$$\big\langle R_t q_{t,i}^C,\, R_s (c_s^{KV} W_i^{UK}) \big\rangle = q_{t,i}^C \, \underbrace{R_{s - t} (W_i^{UK})^\top}_{\text{depends on relative lag } s - t!} (c_s^{KV})^\top$$
Because the position-dependent rotation $R_{s-t}$ sits *between* $q_{t,i}^C$ and $(W_i^{UK})^\top$, $W_i^{UK}$ **cannot** be absorbed into $q_{t,i}^C$ independently of past token positions $s \le t$! Inference would be forced to recompute or cache $k_{s,i}^C$ for all $n_h$ heads, destroying KV-cache compression.

#### Decoupled RoPE & Bilinear Matrix Absorption Proof
DeepSeek-V2 resolves this obstruction by splitting each query/key into an **unrotated content vector** and a **small decoupled RoPE vector** ($d_h^R \ll d_h$) with a *single shared* positional key $k_s^R = R_s(x_s W^{KR}) \in \mathbb{R}^{d_h^R}$:
$$q_{t,i} = \big[q_{t,i}^C \,;\, q_{t,i}^R\big] \in \mathbb{R}^{d_h + d_h^R}, \qquad k_{s,i} = \big[c_s^{KV} W_i^{UK} \,;\, k_s^R\big] \in \mathbb{R}^{d_h + d_h^R}$$

**Proposition (Matrix-Absorbed Latent Decoding)**. *For all $t \ge s$ and head $i \in \{1, \dots, n_h\}$, defining the absorbed latent query $\tilde{q}_{t,i}^C = q_{t,i}^C (W_i^{UK})^\top \in \mathbb{R}^{d_c}$ yields identical attention logits and outputs without materializing $K^C$ or $V^C$:*
$$s_{t,s}^{(i)} = \frac{\langle q_{t,i}, k_{s,i} \rangle}{\sqrt{d_h + d_h^R}} = \frac{\langle \tilde{q}_{t,i}^C, c_s^{KV} \rangle + \langle q_{t,i}^R, k_s^R \rangle}{\sqrt{d_h + d_h^R}}$$
$$o_{t,i} = \sum_{s \le t} \alpha_{t,s}^{(i)} \!\left(c_s^{KV} W_i^{UV}\right) = \left(\sum_{s \le t} \alpha_{t,s}^{(i)} c_s^{KV}\right) W_i^{UV}$$

*Proof.* Immediate by bilinearity of the Euclidean inner product and distributivity of right-multiplication by $W_i^{UV}$ over finite convex combinations $\sum_{s \le t} \alpha_{t,s}^{(i)} c_s^{KV}$. $\square$

>Verified numerically to $\|\cdot\|_\infty < 10^{-5}$ in [`tests/test_attention.py`](../tests/test_attention.py).

---

## 4. Asymptotic Complexity & KV-Cache Scaling Benchmark

### 4.1 Theoretical Summary Table

| Architecture | Cached State per Token & Layer | Cache Scalars / Token / Layer | Compression Ratio vs. MHA | Decode Context FLOPs / Layer ($L_q=1$, history $S$) | Decode Attention Arithmetic Intensity (BF16, 2 B/elem) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **MHA** | $(K_t, V_t) \in \mathbb{R}^{2 \times n_h \times d_h}$ | $2 n_h d_h$ | $1\times$ | $4 n_h d_h S$ | $1.0\text{ FLOP/B}$ |
| **GQA** | $(K_t, V_t) \in \mathbb{R}^{2 \times n_{kv} \times d_h}$ | $2 n_{kv} d_h$ | $\dfrac{n_h}{n_{kv}}\times$ | $4 n_h d_h S$ | $\dfrac{n_h}{n_{kv}}\text{ FLOPs/B}$ |
| **MQA** | $(k_t, v_t) \in \mathbb{R}^{2 \times 1 \times d_h}$ | $2 d_h$ | $n_h\times$ | $4 n_h d_h S$ | $n_h\text{ FLOPs/B}$ |
| **MLA** | $(c_t^{KV}, k_t^R) \in \mathbb{R}^{d_c + d_h^R}$ | $d_c + d_h^R$ | $\dfrac{2 n_h d_h}{d_c + d_h^R}\times$ | $2 n_h (2 d_c + d_h^R) S$ | $\dfrac{n_h (2 d_c + d_h^R)}{d_c + d_h^R}\text{ FLOPs/B}$ |

### 4.2 Benchmark Measurements (`FineWeb-Edu` Backbone: $d_{\text{model}}=512, N=8, n_h=8, d_h=64$)

 Evaluated at context length $L = 2048$ and batch size $B = 8$ (`BF16`/`FP16`):

| Mechanism | Total Params | Attn Params | KV Elems/Tok/Layer | KV-Cache @ L=2048 (B=8, BF16) | Compression vs MHA | Prefill GFLOPs (B=1) | Decode AI (FLOPs/Byte) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MHA** | 51.45M | 8.39M | 1024 | 256.00 MB | **1.00x** | 279.44 | 1.00 |
| **GQA** ($n_{kv}=2$) | 48.31M | 5.24M | 256 | 64.00 MB | **4.00x** | 266.56 | 4.00 |
| **MLA** ($d_c=128, d_h^R=32$) | 49.49M | 6.42M | 160 | 40.00 MB | **6.40x** | 288.57 | 14.40 |
| **MQA** ($n_{kv}=1$) | 47.78M | 4.72M | 128 | 32.00 MB | **8.00x** | 264.41 | 8.00 |

![KV-Cache & FLOPs Scaling](figures/kv_cache_scaling.png)

**Key Roofline Insight**: Standard MHA decoding executes only **1.00 FLOP per byte** of KV-cache read from HBM, placing it deep inside the memory-bandwidth-bound regime of modern accelerators (where ridge points typically lie at $100\text{–}300\text{ FLOPs/Byte}$). Matrix-absorbed **MLA** simultaneously cuts KV-cache HBM traffic by **6.40x** ($256\text{ MB} \to 40\text{ MB}$) and raises attention arithmetic intensity to **14.40 FLOPs/Byte**, utilizing idle Tensor Core compute to preserve multi-head latent expressivity near MQA memory cost.

---

## 5. Experimental Protocol (TinyStories & FineWeb-Edu)

All runs use the GPT-2 BPE vocabulary (`tiktoken`, padded to $V = 50{,}304 = 786 \times 64$), AdamW ($\beta_1 = 0.9, \beta_2 = 0.95$, weight decay $0.1$ strictly on $\ge 2\text{D}$ weight tensors), gradient clipping ($1.0$), linear warmup ($10\%$ of steps), cosine learning-rate decay to $0.1 \eta_{\max}$, and automatic mixed precision (`BF16`/`FP16`), tracked in **MLflow**:

1. **Stage 1 — Convergence & Implementation Validation (`TinyStories`, $L = 512$)**:
   - Backbone: $d_{\text{model}} = 384, N = 6, n_h = 6, d_h = 64, d_{ff} = 1024$ (`configs/tinystories/{mha,mqa,gqa,mla}.yaml`).
   - Metrics tracked: `val.loss`, `val.perplexity`, `val.bits_per_token`, `perf.tokens_per_sec`.
2. **Stage 2 — Long-Context Perplexity & KV-Cache Trade-off (`FineWeb-Edu` `sample-10BT`, $L \in \{1024, 2048\}$)**:
   - Backbone: $d_{\text{model}} = 512, N = 8, n_h = 8, d_h = 64, d_{ff} = 1408$ (`configs/fineweb_edu/*.yaml`).
   - Direct long-context scaling evaluation between `gqa_2048.yaml` and `mla_2048.yaml` under an identical effective token budget ($65{,}536$ tokens/step via gradient accumulation).

### Validation Perplexity Results (`TinyStories`, $L = 512$, Apple M1 Pro MPS `BF16`, 1,500 Steps / 24.6M Tokens)

| Mechanism | Total / Non-Emb Params | KV-Cache ($B=1, L=512$, BF16) | Compression vs. MHA | Decode AI (FLOPs/B) | Val Loss (nats) | Val Perplexity | Val Bits/Tok | Throughput (tok/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MHA** ($n_{kv}=6$) | 29.94M / 10.62M | 4.50 MB | **1.00x** | 1.00 | **2.0336** | **7.64** | **2.934** | 4,876 |
| **MQA** ($n_{kv}=1$) | 28.46M / 9.15M | **0.75 MB** | **6.00x** | 6.00 | 2.0462 | 7.74 | 2.952 | 4,727 |
| **GQA** ($n_{kv}=2$) | 28.76M / 9.44M | 1.50 MB | **3.00x** | 3.00 | *in progress* | *in progress* | *in progress* | — |
| **MLA** ($d_c=96, d_h^R=32$) | 29.13M / 9.81M | **0.75 MB** | **6.00x** | **10.50** | *in progress* | *in progress* | *in progress* | — |

![TinyStories Empirical Convergence](figures/tinystories_convergence.png)

**Preliminary Empirical Observation (MHA vs. MQA)**: Compressing all 6 Key-Value heads into a single shared KV head (`MQA`) reduces the KV-cache memory footprint by **6.00x** (`4.50 MB` $\to$ `0.75 MB`) and cuts attention parameters by **41.7%** (`3.54M` $\to$ `2.06M`), while incurring a measurable validation perplexity penalty of **$+0.10$ PPL** (`7.641` $\to$ `7.739`, $+0.0127$ nats/token consistently across steps $100$–$1500$). The remaining runs (**GQA** and **DeepSeek-V2 MLA**, which matches MQA's exact `0.75 MB` KV-cache budget while preserving multi-head latent expressivity) evaluate how much of this capacity gap is recovered.

---

## 6. References

1. Vaswani et al. (2017). *Attention Is All You Need*. NeurIPS 2017.
2. Zhang & Sennrich (2019). *Root Mean Square Layer Normalization*. NeurIPS 2019.
3. Shazeer (2019). *Fast Transformer Decoding: One Write-Head is All You Need*. arXiv:1911.02150.
4. Shazeer (2020). *GLU Variants Improve Transformer*. arXiv:2002.05202.
5. Su et al. (2021). *RoFormer: Enhanced Transformer with Rotary Position Embedding*. arXiv:2104.09864.
6. Ainslie et al. (2023). *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*. EMNLP 2023.
7. DeepSeek-AI (2024). *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*. arXiv:2405.04434.
