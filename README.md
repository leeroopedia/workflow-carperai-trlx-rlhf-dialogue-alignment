# RLHF Dialogue Alignment

> Align dialogue language models to be helpful and harmless using SFT, ILQL, and PPO on the Anthropic HH-RLHF dataset with trlX.

## Overview

### What is this?

This workflow trains language models to produce helpful, harmless, and honest dialogue responses. It takes a pre-trained language model and fine-tunes it on human preference data so that its responses better match what humans consider good assistant behavior.

### Why use this?

Out-of-the-box language models often produce outputs that are unhelpful, harmful, or misaligned with user intent. Manual prompt engineering is fragile and doesn't generalize. This workflow systematically improves model behavior by learning from thousands of human-annotated dialogue preference comparisons, producing models that consistently generate better responses.

### When to use this?

Use this workflow when you need to:

- Train a chatbot or dialogue assistant that follows human preferences
- Compare different RLHF training approaches (SFT vs. offline RL vs. online RL) on the same task
- Fine-tune models at different scales (125M to 20B parameters) for alignment research
- Reproduce Anthropic HH-RLHF alignment experiments with the trlX framework

**Example use cases:**
- Building a helpful customer support assistant
- Training a coding assistant to avoid harmful outputs
- Researching alignment techniques across model scales
- Creating a baseline aligned model for downstream fine-tuning

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU(s) — minimum 1x A100 40GB for the 125M scale, 8x A100 80GB for GPT-J-6B
- ~50 GB disk space for model weights and datasets

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-carperai-trlx-rlhf-dialogue-alignment.git
cd workflow-carperai-trlx-rlhf-dialogue-alignment
pip install -r requirements.txt
```

### Basic Usage

```bash
# Simplest: SFT training (no reward model needed during training)
python scripts/train_sft.py

# ILQL with a smaller model for faster iteration
python scripts/train_ilql.py --config-name 125M

# PPO with reward model (requires extra GPU for reward model)
python scripts/train_ppo.py --config-name 125M
```

---

## Project Structure

```
workflow-carperai-trlx-rlhf-dialogue-alignment/
├── README.md
├── requirements.txt
├── .gitignore
├── config/                          # Training configurations (YAML)
│   ├── ppo_default.yaml             # PPO hyperparameters
│   ├── ilql_default.yaml            # ILQL hyperparameters
│   └── sft_default.yaml             # SFT hyperparameters
├── src/                             # Core library code
│   ├── __init__.py
│   ├── data/                        # Dataset loading & preprocessing
│   │   ├── __init__.py
│   │   └── dataset.py               # HH-RLHF loaders for PPO/ILQL/SFT
│   ├── models/                      # Model architectures
│   │   ├── __init__.py
│   │   └── reward_model.py          # GPT-J reward model + factory
│   ├── training/                    # Training configuration builders
│   │   ├── __init__.py
│   │   └── configs.py               # Config factories with scale presets
│   └── utils/                       # Shared utilities
│       ├── __init__.py
│       └── helpers.py               # YAML loading, stop sequences
├── scripts/                         # Runnable entry points
│   ├── train_ppo.py                 # PPO training script
│   ├── train_ilql.py                # ILQL training script
│   ├── train_sft.py                 # SFT training script
│   └── export_to_triton.py          # Export reward model for Triton
└── tests/                           # Unit tests
    ├── __init__.py
    ├── test_configs.py              # Config builder tests
    └── test_data.py                 # Data preprocessing tests
```

**Why this structure?** This is an ML training workflow with three distinct training methods sharing common data loading and reward model infrastructure. The `src/` package separates concerns (data, models, training, utils) while `scripts/` provides one entry point per training method. Config files are in YAML for easy editing without touching code. This mirrors standard ML project conventions and scales well as you add new training methods or model architectures.

---

## Configuration

Each training method has a default YAML config in `config/` and a programmatic config builder in `src/training/configs.py`. The builders support model scale presets via `--config-name`.

### Model Scale Presets

| Scale | Model | PPO Batch Size | ILQL Batch Size | GPU Requirement |
|-------|-------|----------------|-----------------|-----------------|
| `125M` | Pythia-125M | 32 | 16 | 1x A100 40GB |
| `1B` | Pythia-1B/1.4B | 8 | 8 | 2x A100 40GB |
| `6B` | Pythia-6B/6.9B | 4 | 4 | 4x A100 80GB |
| `20B` | GPT-NeoX-20B | 1 | 1 | 8x A100 80GB |
| *(default)* | GPT-J-6B | 4 | 4 | 8x A100 80GB |

### Key PPO Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `method.num_rollouts` | Experiences generated per batch | `64` |
| `method.ppo_epochs` | Optimization passes per batch | `4` |
| `method.init_kl_coef` | Initial KL penalty coefficient | `0.05` |
| `method.cliprange` | PPO clipping range | `0.2` |
| `method.gen_kwargs.max_new_tokens` | Max response length | `128` |
| `train.eval_interval` | Steps between evaluations | `500` |

### Key ILQL Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `method.tau` | Expectile regression parameter | `0.6` |
| `method.gamma` | Discount factor | `0.99` |
| `method.cql_scale` | Conservative Q-learning loss weight | `0.1` |
| `method.two_qs` | Use double Q-heads | `true` |
| `method.gen_kwargs.beta` | Advantage weighting strengths | `[1, 4]` |

### Overriding Parameters

Pass JSON overrides via `--hparams`:

```bash
python scripts/train_ppo.py --config-name 125M \
    --hparams '{"train": {"total_steps": 5000, "batch_size": 16}}'
```

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Choose a Training Method

| Method | Type | Data Used | Complexity | Quality Ceiling |
|--------|------|-----------|------------|-----------------|
| **SFT** | Supervised | Chosen responses only | Low | Limited by data |
| **ILQL** | Offline RL | Chosen + rejected pairs | Medium | Better than SFT |
| **PPO** | Online RL | Generated + reward model | High | Can exceed data |

#### 2. Run Training

**SFT (recommended starting point):**
```bash
python scripts/train_sft.py
```

**ILQL (offline RL, uses both chosen and rejected data):**
```bash
python scripts/train_ilql.py --config-name 125M
```

**PPO (online RL with reward model):**
```bash
# PPO reserves the last GPU for the reward model
python scripts/train_ppo.py --config-name 125M
```

#### 3. Multi-GPU Training

All scripts work with HuggingFace Accelerate for distributed training:

```bash
# PPO on 7 GPUs (8th hosts reward model)
accelerate launch --num_processes 7 \
    --config_file configs/accelerate/zero2-bf16.yaml \
    scripts/train_ppo.py --config-name 125M

# ILQL on 8 GPUs
accelerate launch --num_processes 8 \
    --config_file configs/accelerate/zero2-bf16.yaml \
    scripts/train_ilql.py --config-name 1B
```

#### 4. Optional: Triton Reward Model Server

For scalable multi-node PPO training, export the reward model to Triton:

```bash
# Export reward model
python scripts/export_to_triton.py \
    --base-model EleutherAI/gpt-j-6B \
    --checkpoint Dahoas/gptj-rm-static \
    --revision 676bfd4d

# Start Triton (using Docker)
docker run --gpus '"device=7"' --rm -p 8001:8001 \
    -v $(pwd)/model_store:/model_store \
    nvcr.io/nvidia/tritonserver:22.08-pyt-python-py3 \
    tritonserver --model-repository=/model_store

# Train with Triton-served rewards
TRITON_HOST=localhost:8001/gptj-rm-static \
    python scripts/train_ppo.py --config-name 125M
```

### Environment Variables

| Variable | Description | Example |
|----------|-------------|---------|
| `CONFIG_NAME` | Legacy scale selection (use `--config-name` instead) | `125M` |
| `TRITON_HOST` | Triton server URL for reward model | `localhost:8001/gptj-rm-static` |
| `RANK` | Distributed training rank (set by accelerate) | `0` |

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project follows standard Python conventions with type hints on all public function signatures. Docstrings use Google style.

---

## References

- [CarperAI/trlx](https://github.com/CarperAI/trlx) — The trlX framework for RLHF training
- [Training a Helpful and Harmless Assistant](https://arxiv.org/abs/2204.05862) — Anthropic's paper on HH-RLHF
- [Dahoas/rm-static](https://huggingface.co/datasets/Dahoas/rm-static) — HH-RLHF dataset (PPO format)
- [Dahoas/full-hh-rlhf](https://huggingface.co/datasets/Dahoas/full-hh-rlhf) — HH-RLHF dataset (full)
- [Dahoas/gptj-rm-static](https://huggingface.co/Dahoas/gptj-rm-static) — Pre-trained GPT-J reward model
- [trlX Documentation](https://trlX.readthedocs.io)
- [Pre-trained aligned models](https://huggingface.co/reciprocate)

---

## License

This project is provided for research and educational purposes. See the [CarperAI/trlx](https://github.com/CarperAI/trlx) repository for the original license terms.
