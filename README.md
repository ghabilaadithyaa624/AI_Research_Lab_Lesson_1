# AI Research Lab — Lesson 1: Tiny GPT from Scratch

An educational, character-level decoder-only Transformer (`TinyGPT`) implemented in PyTorch and trained from random initialization on a small local corpus. Designed to demonstrate core Transformer mechanics, causal self-attention, training/validation loss tracking, and autoregressive sampling on Windows GPUs (e.g., RTX 3050 6 GB) or CPU-only machines.

> **Scope note:** This is a learning exercise for Transformer fundamentals and optimization dynamics, **not** a general-purpose language model.

## Features

- **Decoder-Only Transformer (`model.py`)**: Multi-head `CausalSelfAttention` (via `torch.nn.functional.scaled_dot_product_attention(..., is_causal=True)`), `LayerNorm`, GELU feed-forward `TransformerBlock`s, token/positional embeddings, and weight-tied/linear vocabulary projection.
- **Reproducible Training Loop (`train.py`)**: Deterministic 85/15 train/validation line split, AdamW optimizer, periodic validation evaluation, CSV loss logging (`results/loss.csv`), and checkpoint saving (`results/tiny_gpt.pt`).
- **Text Generation (`generate.py`)**: Autoregressive character-level sampling from saved checkpoints given a `--prompt` and `--tokens` budget.
- **Hardware Verification (`check_gpu.py`)**: Quick check for PyTorch version and CUDA GPU availability.

## Project Structure

```text
.
├── check_gpu.py       # Checks PyTorch & CUDA device availability
├── model.py           # CausalSelfAttention, TransformerBlock, and TinyGPT
├── train.py           # Training and validation loop with CLI hyperparameters
├── generate.py        # Text generation from trained checkpoint
├── sample_data.txt    # Toy educational text corpus
└── .gitignore
```

## Setup (Windows PowerShell)

1. Create and activate a virtual environment (Python 3.11 or 3.12 recommended):

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

2. Install PyTorch (follow <https://pytorch.org/get-started/locally/> for CUDA support, or install CPU-only):

```powershell
.\.venv\Scripts\python.exe -m pip install torch
```

3. Verify hardware detection:

```powershell
.\.venv\Scripts\python.exe check_gpu.py
```

## Usage

### Train the model

```powershell
.\.venv\Scripts\python.exe train.py --steps 250
```

Quick smoke test or custom architecture flags:

```powershell
.\.venv\Scripts\python.exe train.py --steps 10
.\.venv\Scripts\python.exe train.py --steps 250 --layers 2 --width 64 --heads 4 --context 64
```

### Generate text

```powershell
.\.venv\Scripts\python.exe generate.py --prompt "robot" --tokens 150
```

Outputs are written to `results/tiny_gpt.pt` and `results/loss.csv` (ignored by Git).

## Research Questions

1. Why does the model require a **causal** attention mask?
2. Is validation loss consistently improving, and what happens if it rises while training loss falls?
3. How do `--layers` and `--width` affect parameter count, speed, and generalization?
4. Why is a character-level toy model not a general-purpose chatbot?

## References

- [PyTorch Local Installation Guide](https://pytorch.org/get-started/locally/)
- [PyTorch Transformer Tutorials](https://docs.pytorch.org/tutorials/)
- [Karpathy's nanochat Reference](https://github.com/karpathy/nanochat)
