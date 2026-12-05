# Transformer From Scratch: MHA vs MQA vs GQA vs MLA Ablation

A mathematical and empirical implementation of a modern **Causal Transformer Language Model** built entirely from tensor primitives in PyTorch, paired with a systematic ablation of **KV-Cache compression architectures** and **FLOPs / Memory-Bandwidth regimes**.

## Architectural Scope

- **Backbone Primitives (From Scratch)**:
  - **RMSNorm** (Root Mean Square Layer Normalization in FP32 precision)
  - **RoPE** (Rotary Positional Embeddings with relative-position inner-product invariance)
  - **SwiGLU** (Swish-Gated Linear Unit feed-forward network with $\frac{8}{3}d_{\text{model}}$ parameter-parity scaling)
- **Attention Mechanisms & KV-Cache Ablation**:
  - **MHA** (*Multi-Head Attention*): $n_{kv} = n_h$, cache footprint $2 n_h d_h$ elements/token/layer.
  - **MQA** (*Multi-Query Attention*, Shazeer 2019): $n_{kv} = 1$, cache footprint $2 d_h$ elements/token/layer.
  - **GQA** (*Grouped-Query Attention*, Ainslie et al. 2023): $1 < n_{kv} < n_h$, cache footprint $2 n_{kv} d_h$ elements/token/layer.
  - **MLA** (*Multi-Head Latent Attention*, DeepSeek-V2 2024): Low-rank joint KV latent compression $c_t^{KV} \in \mathbb{R}^{d_c}$ with **decoupled RoPE** $k_t^R \in \mathbb{R}^{d_h^R}$ and **matrix-absorbed latent inference**, achieving cache footprint $d_c + d_h^R$ elements/token/layer.
- **Experimental Pipeline**:
  - **Tokenizer**: GPT-2 BPE (`tiktoken`, padded to $V = 50{,}304 = 786 \times 64$).
  - **Validation Corpus**: `TinyStories` for rapid convergence verification and MLflow tracking sanity checks.
  - **Long-Context Corpus**: `FineWeb-Edu` ($L \in \{1024, 2048\}$) for long-context perplexity and KV-cache scaling benchmarks.

## Repository Layout

```text
transformer_from_scratch/
├── configs/                  # Reproducible YAML experiment configurations
├── report/                   # Scientific ablation analysis & benchmark figures
├── src/
│   └── transformer_from_scratch/
│       ├── config.py         # Typed dataclass schemas & theoretical KV-cache math
│       ├── layers/           # RMSNorm, SwiGLU, Rotary Positional Embeddings
│       ├── attention/        # MHA, MQA, GQA, DeepSeek MLA & KV-Cache managers
│       ├── model/            # Pre-Norm Causal Transformer LM & FLOPs accounting
│       ├── data/             # tiktoken BPE pipeline & zero-copy memmap datasets
│       ├── train/            # AdamW, cosine LR, AMP trainer & MLflow tracking
│       └── benchmark/        # Analytical & empirical KV-Cache / FLOPs suite
└── tests/                    # Unit tests & mathematical invariant checks
```

## Development Setup

Managed with [`uv`](https://docs.astral.sh/uv/) (Python $\ge 3.12$):

```bash
uv sync
uv run pytest
uv run ruff check .
```
