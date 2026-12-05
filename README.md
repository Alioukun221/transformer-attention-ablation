# Causal Transformer From Scratch: MHA vs. MQA vs. GQA vs. DeepSeek-V2 MLA

A from-scratch PyTorch implementation and mathematical study of a modern **Pre-Norm Causal Transformer Language Model** (**RMSNorm**, **RoPE**, **SwiGLU**), evaluating **KV-Cache compression architectures**, **Bilinear Matrix Absorption**, and **Roofline FLOPs / Memory-Bandwidth scaling**.

![KV-Cache & FLOPs Scaling](report/figures/kv_cache_scaling.png)

---

## Highlights

- **Zero Black-Box Layers**: Every primitive (`RMSNorm`, $SO(d)$ planar `RotaryEmbedding`, `SwiGLU`, causal scaled dot-product attention, `StandardLayerCache`, and `LatentLayerCache`) is written directly from tensor operations without `nn.MultiheadAttention` or `nn.Transformer`.
- **Four Interchangeable Attention Architectures**:
  - **MHA** (*Multi-Head Attention*): $n_{kv} = n_h$, $2 n_h d_h$ cached elements/token/layer.
  - **GQA** (*Grouped-Query Attention*, Ainslie et al. 2023): $1 < n_{kv} < n_h$, $2 n_{kv} d_h$ cached elements/token/layer (**4.0x** compression at $n_h=8, n_{kv}=2$).
  - **MQA** (*Multi-Query Attention*, Shazeer 2019): $n_{kv} = 1$, $2 d_h$ cached elements/token/layer (**8.0x** compression).
  - **MLA** (*Multi-Head Latent Attention*, DeepSeek-V2 2024): Low-rank joint KV bottleneck $c_t^{KV} \in \mathbb{R}^{d_c}$ paired with **decoupled shared RoPE** $k_t^R \in \mathbb{R}^{d_h^R}$ and **matrix-absorbed latent decoding**, caching only $d_c + d_h^R$ elements/token/layer (**6.4x** compression, **14.4x** Roofline arithmetic intensity).
- **Algebraic Invariants Proven by Unit Tests** (`tests/`):
  - RoPE $SO(d)$ norm preservation $\|R_{\Theta, m}^d x\|_2 = \|x\|_2$ and relative-position inner-product invariance $\langle R_m q, R_n k \rangle = \langle R_{m-n} q, k \rangle$.
  - **MLA Matrix Absorption Equivalence**: full materialized attention vs. matrix-absorbed latent attention match to $< 10^{-5}$ (`test_mla_matrix_absorption_theorem_equivalence`).
  - **Prefill + Step-by-Step KV-Cache Equivalence** and **Byte-Exact Cache Footprint Verification** across all four variants.
- **Full Research Pipeline**:
  - Streaming `tiktoken` (`gpt2`) BPE tokenization into zero-copy `uint16` `np.memmap` shards for **TinyStories** and **FineWeb-Edu** (`sample-10BT`, $L \in \{1024, 2048\}$).
  - Mixed-precision (`BF16`/`FP16`) AdamW trainer with cosine annealing, gradient accumulation, checkpointing, and **MLflow** tracking.

---

## Benchmark Summary ($d_{\text{model}}=512, N=8, n_h=8, d_h=64$ @ $L=2048, B=8$)

| Mechanism | Total Params | Attn Params | KV Elems/Tok/Layer | KV-Cache @ L=2048 (B=8, BF16) | Compression vs MHA | Prefill GFLOPs (B=1) | Decode AI (FLOPs/Byte) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MHA** | 51.45M | 8.39M | 1024 | 256.00 MB | **1.00x** | 279.44 | 1.00 |
| **GQA** ($n_{kv}=2$) | 48.31M | 5.24M | 256 | 64.00 MB | **4.00x** | 266.56 | 4.00 |
| **MLA** ($d_c=128, d_h^R=32$) | 49.49M | 6.42M | 160 | 40.00 MB | **6.40x** | 288.57 | 14.40 |
| **MQA** ($n_{kv}=1$) | 47.78M | 4.72M | 128 | 32.00 MB | **8.00x** | 264.41 | 8.00 |

See the full mathematical derivations and Roofline analysis in [`report/ablation_report.md`](report/ablation_report.md).

---

## Empirical Convergence Results (`TinyStories`, $L=512$, Apple M1 Pro MPS `BF16`)

Trained for $1{,}500$ steps ($24.6\text{M}$ tokens, $16{,}384\text{ tokens/step}$) on `roneneldan/TinyStories` ($d_{\text{model}}=384, N=6, n_h=6, d_h=64$):

| Mechanism | Total / Non-Emb Params | KV-Cache ($B=1, L=512$) | Compression | Decode AI | Val Loss | Val PPL | Val Bits/Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MHA** ($n_{kv}=6$) | 29.94M / 10.62M | 4.50 MB | **1.00x** | 1.00 FLOP/B | **2.0336** | **7.64** | **2.934** |
| **MQA** ($n_{kv}=1$) | 28.46M / 9.15M | **0.75 MB** | **6.00x** | 6.00 FLOPs/B | 2.0462 | 7.74 | 2.952 |
| **GQA** ($n_{kv}=2$) | 28.76M / 9.44M | 1.50 MB | **3.00x** | 3.00 FLOPs/B | *scheduled* | *scheduled* | *scheduled* |
| **MLA** ($d_c=96, d_h^R=32$) | 29.13M / 9.81M | **0.75 MB** | **6.00x** | **10.50 FLOPs/B** | *scheduled* | *scheduled* | *scheduled* |

![TinyStories Empirical Convergence](report/figures/tinystories_convergence.png)

---

## Repository Structure

```text
transformer_attention_ablation/
├── configs/
│   ├── tinystories/              # Fast convergence configs (L=512: mha, mqa, gqa, mla)
│   └── fineweb_edu/              # Research ablation configs (L=1024 & L=2048)
├── report/
│   ├── ablation_report.md        # Mathematical derivations & Roofline analysis
│   ├── benchmark_results.csv     # Analytical & empirical KV-cache / FLOPs table
│   └── figures/                  # Publication-grade scaling plots
├── scripts/
│   ├── prepare_data.py           # Streaming tiktoken -> uint16 memmap shard writer
│   ├── train.py                  # Training CLI (--dry-run, --resume, MLflow)
│   ├── benchmark_kv_flops.py     # KV-Cache memory & FLOPs benchmark runner
│   ├── generate.py               # Autoregressive KV-cached text generation
│   └── run_ablation.sh           # End-to-end TinyStories & FineWeb-Edu protocol
├── src/transformer_from_scratch/
│   ├── config.py                 # Typed dataclass schemas & KV-cache equations
│   ├── layers/                   # RMSNorm, SwiGLU, RotaryEmbedding (RoPE)
│   ├── attention/                # CausalSelfAttention (MHA/MQA/GQA), MLA, KVCache
│   ├── model/                    # TransformerBlock, TransformerLM, FLOPs counter
│   ├── data/                     # GPT2Tokenizer & zero-copy MemmapTokenDataset
│   ├── train/                    # AdamW groups, Cosine LR, AMP Trainer + MLflow
│   └── benchmark/                # Theoretical & empirical KV/FLOPs benchmark suite
└── tests/                        # 43 unit & algebraic invariant tests
```

---

## Quickstart

### 1. Environment & Unit Tests

Managed with [`uv`](https://docs.astral.sh/uv/) (Python $\ge 3.12$):

```bash
uv sync
uv run pytest
uv run ruff check .
```

### 2. Run KV-Cache & FLOPs Benchmark (No Training Required)

```bash
uv run python scripts/benchmark_kv_flops.py --out-dir report --batch-size 8
```

### 3. Inspect Model Complexity (`--dry-run`)

```bash
uv run python scripts/train.py --config configs/fineweb_edu/mla_2048.yaml --dry-run
```

### 4. Tokenize Datasets & Launch MLflow Ablation Runs

```bash
# 1) Validation corpus: TinyStories (streaming -> uint16 shards)
uv run python scripts/prepare_data.py \
    --dataset tinystories \
    --out-dir data/tinystories \
    --max-train-tokens 30000000 \
    --max-val-tokens 1500000

uv run python scripts/train.py --config configs/tinystories/mla.yaml

# 2) Long-context corpus: FineWeb-Edu (sample-10BT streaming -> uint16 shards)
uv run python scripts/prepare_data.py \
    --dataset fineweb-edu \
    --out-dir data/fineweb_edu \
    --max-train-tokens 100000000 \
    --max-val-tokens 4000000

uv run python scripts/train.py --config configs/fineweb_edu/mla_2048.yaml
uv run python scripts/train.py --config configs/fineweb_edu/gqa_2048.yaml

# 3) Inspect learning curves & KV-cache metrics in MLflow
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### 5. Autoregressive Text Generation with KV-Cache

```bash
uv run python scripts/generate.py \
    --checkpoint checkpoints/tinystories_mla_L512/best.pt \
    --prompt "Once upon a time, there was a young mathematician" \
    --max-new-tokens 128
```
