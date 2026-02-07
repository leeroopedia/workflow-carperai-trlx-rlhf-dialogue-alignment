"""
Training configuration builders for SFT, ILQL, and PPO methods.

Each builder returns a fully-configured ``TRLConfig`` that can be passed
directly to ``trlx.train()``. Model scale presets (125M, 1B, 6B, 20B)
adjust batch sizes, learning rates, and checkpoint paths automatically.
"""

import logging
from typing import Any, Dict, Optional

from trlx.data.default_configs import (
    ModelConfig,
    OptimizerConfig,
    PPOConfig,
    SchedulerConfig,
    TokenizerConfig,
    TrainConfig,
    TRLConfig,
    ILQLConfig,
    SFTConfig,
)

logger = logging.getLogger(__name__)

# Mapping from scale name to PPO-specific overrides
_PPO_SCALE_PRESETS: Dict[str, Dict[str, Any]] = {
    "125M": dict(
        batch_size=32,
        total_steps=1500,
        checkpoint_dir="checkpoints/ppo_hh_125M",
        model_path="Dahoas/pythia-125M-static-sft",
        tokenizer_path="EleutherAI/gpt-neox-20b",
        num_rollouts=128,
    ),
    "1B": dict(
        batch_size=8,
        total_steps=2500,
        lr=6e-6,
        checkpoint_dir="checkpoints/ppo_hh_1B",
        model_path="Dahoas/pythia-1B-static-sft",
        tokenizer_path="EleutherAI/gpt-neox-20b",
        chunk_size=16,
    ),
    "6B": dict(
        batch_size=4,
        seq_length=512,
        total_steps=6000,
        checkpoint_dir="checkpoints/ppo_hh_6B",
        model_path="Dahoas/pythia-6B-static-sft",
        tokenizer_path="EleutherAI/gpt-neox-20b",
        chunk_size=16,
    ),
    "20B": dict(
        seq_length=512,
        batch_size=1,
        total_steps=8000,
        lr=1e-6,
        checkpoint_dir="checkpoints/ppo_hh_20B",
        model_path="EleutherAI/gpt-neox-20b",
        tokenizer_path="EleutherAI/gpt-neox-20b",
        num_rollouts=16,
        chunk_size=4,
        ppo_epochs=2,
    ),
}

# Mapping from scale name to ILQL-specific overrides
_ILQL_SCALE_PRESETS: Dict[str, Dict[str, Any]] = {
    "125M": dict(
        batch_size=16,
        checkpoint_dir="checkpoints/ilql_hh_125M",
        model_path="EleutherAI/pythia-125m-deduped",
        tokenizer_path="EleutherAI/gpt-neox-20b",
    ),
    "1B": dict(
        batch_size=8,
        checkpoint_dir="checkpoints/ilql_hh_1B",
        model_path="EleutherAI/pythia-1.4b-deduped",
        tokenizer_path="EleutherAI/gpt-neox-20b",
    ),
    "6B": dict(
        batch_size=4,
        checkpoint_dir="checkpoints/ilql_hh_6B",
        model_path="EleutherAI/pythia-6.9b-deduped",
        tokenizer_path="EleutherAI/gpt-neox-20b",
    ),
    "20B": dict(
        batch_size=1,
        total_steps=3000,
        checkpoint_dir="checkpoints/ilql_hh_20B",
        model_path="EleutherAI/gpt-neox-20b",
        tokenizer_path="EleutherAI/gpt-neox-20b",
    ),
}


def build_ppo_config(
    config_name: Optional[str] = None,
    hparams: Optional[Dict[str, Any]] = None,
) -> TRLConfig:
    """Build a TRLConfig for PPO training on HH-RLHF dialogue.

    Args:
        config_name: Model scale preset (``"125M"``, ``"1B"``, ``"6B"``, ``"20B"``).
            If None, defaults to GPT-J-6B.
        hparams: Additional hyperparameter overrides applied via ``TRLConfig.update``.

    Returns:
        Configured ``TRLConfig`` ready for ``trlx.train()``.
    """
    config = TRLConfig(
        train=TrainConfig(
            seq_length=1024,
            epochs=10000,
            total_steps=10000,
            batch_size=4,
            checkpoint_interval=10000,
            eval_interval=500,
            pipeline="PromptPipeline",
            trainer="AcceleratePPOTrainer",
            checkpoint_dir="checkpoints/ppo_hh",
        ),
        model=ModelConfig(
            model_path="EleutherAI/gpt-j-6B",
            num_layers_unfrozen=2,
        ),
        tokenizer=TokenizerConfig(
            tokenizer_path="EleutherAI/gpt-j-6B",
            truncation_side="left",
        ),
        optimizer=OptimizerConfig(
            name="adamw",
            kwargs=dict(lr=8e-6, betas=(0.9, 0.95), eps=1.0e-8, weight_decay=1.0e-6),
        ),
        scheduler=SchedulerConfig(
            name="cosine_annealing",
            kwargs=dict(T_max=10000, eta_min=8e-6),
        ),
        method=PPOConfig(
            name="PPOConfig",
            num_rollouts=64,
            chunk_size=16,
            ppo_epochs=4,
            init_kl_coef=0.05,
            target=6,
            horizon=10000,
            gamma=1,
            lam=0.95,
            cliprange=0.2,
            cliprange_value=0.2,
            vf_coef=1,
            scale_reward="running",
            ref_mean=None,
            ref_std=None,
            cliprange_reward=10,
            gen_kwargs=dict(
                max_new_tokens=128,
                top_k=0,
                top_p=1.0,
                do_sample=True,
            ),
        ),
    )

    if config_name and config_name in _PPO_SCALE_PRESETS:
        preset = _PPO_SCALE_PRESETS[config_name]
        logger.info("Applying PPO scale preset: %s", config_name)
        config.train.batch_size = preset.get("batch_size", config.train.batch_size)
        config.train.total_steps = preset.get("total_steps", config.train.total_steps)
        config.train.seq_length = preset.get("seq_length", config.train.seq_length)
        config.train.checkpoint_dir = preset.get("checkpoint_dir", config.train.checkpoint_dir)
        config.model.model_path = preset.get("model_path", config.model.model_path)
        config.tokenizer.tokenizer_path = preset.get("tokenizer_path", config.tokenizer.tokenizer_path)
        if "lr" in preset:
            config.optimizer.kwargs["lr"] = preset["lr"]
            config.scheduler.kwargs["eta_min"] = preset["lr"]
        if "num_rollouts" in preset:
            config.method.num_rollouts = preset["num_rollouts"]
        if "chunk_size" in preset:
            config.method.chunk_size = preset["chunk_size"]
        if "ppo_epochs" in preset:
            config.method.ppo_epochs = preset["ppo_epochs"]

    if hparams:
        config = TRLConfig.update(config, hparams)

    return config


def build_ilql_config(
    config_name: Optional[str] = None,
    hparams: Optional[Dict[str, Any]] = None,
) -> TRLConfig:
    """Build a TRLConfig for ILQL training on HH-RLHF dialogue.

    Args:
        config_name: Model scale preset (``"125M"``, ``"1B"``, ``"6B"``, ``"20B"``).
            If None, defaults to GPT-J-6B.
        hparams: Additional hyperparameter overrides.

    Returns:
        Configured ``TRLConfig`` ready for ``trlx.train()``.
    """
    config = TRLConfig(
        train=TrainConfig(
            seq_length=1024,
            batch_size=4,
            epochs=100,
            total_steps=20000,
            checkpoint_interval=10000,
            eval_interval=1000,
            pipeline="PromptPipeline",
            trainer="AccelerateILQLTrainer",
            checkpoint_dir="checkpoints/ilql_hh",
        ),
        model=ModelConfig(
            model_path="EleutherAI/gpt-j-6B",
            num_layers_unfrozen=-1,
        ),
        tokenizer=TokenizerConfig(
            tokenizer_path="EleutherAI/gpt-j-6B",
            truncation_side="left",
        ),
        optimizer=OptimizerConfig(
            name="adamw",
            kwargs=dict(lr=1e-6, betas=(0.9, 0.95), eps=1.0e-8, weight_decay=1.0e-6),
        ),
        scheduler=SchedulerConfig(
            name="cosine_annealing",
            kwargs=dict(T_max=1000000000, eta_min=1e-6),
        ),
        method=ILQLConfig(
            name="ilqlconfig",
            tau=0.6,
            gamma=0.99,
            cql_scale=0.1,
            awac_scale=1,
            alpha=0.0001,
            beta=0,
            steps_for_target_q_sync=1,
            two_qs=True,
            gen_kwargs=dict(max_new_tokens=128, top_k=20, beta=[1, 4], temperature=1.0),
        ),
    )

    if config_name and config_name in _ILQL_SCALE_PRESETS:
        preset = _ILQL_SCALE_PRESETS[config_name]
        logger.info("Applying ILQL scale preset: %s", config_name)
        config.train.batch_size = preset.get("batch_size", config.train.batch_size)
        config.train.total_steps = preset.get("total_steps", config.train.total_steps)
        config.train.checkpoint_dir = preset.get("checkpoint_dir", config.train.checkpoint_dir)
        config.model.model_path = preset.get("model_path", config.model.model_path)
        config.tokenizer.tokenizer_path = preset.get("tokenizer_path", config.tokenizer.tokenizer_path)

    if hparams:
        config = TRLConfig.update(config, hparams)

    return config


def build_sft_config(
    hparams: Optional[Dict[str, Any]] = None,
) -> TRLConfig:
    """Build a TRLConfig for SFT training on HH-RLHF dialogue.

    SFT uses a single configuration (GPT-J-6B) as it serves as the baseline
    and warm-start for the other methods.

    Args:
        hparams: Additional hyperparameter overrides.

    Returns:
        Configured ``TRLConfig`` ready for ``trlx.train()``.
    """
    config = TRLConfig(
        train=TrainConfig(
            seq_length=1024,
            epochs=100,
            total_steps=10000,
            batch_size=4,
            checkpoint_interval=10000,
            eval_interval=1000,
            pipeline="PromptPipeline",
            trainer="AccelerateSFTTrainer",
            checkpoint_dir="checkpoints/sft_hh",
        ),
        model=ModelConfig(
            model_path="EleutherAI/gpt-j-6B",
            num_layers_unfrozen=-1,
        ),
        tokenizer=TokenizerConfig(
            tokenizer_path="EleutherAI/gpt-j-6B",
            truncation_side="left",
        ),
        optimizer=OptimizerConfig(
            name="adamw",
            kwargs=dict(lr=1e-6, betas=(0.9, 0.95), eps=1.0e-8, weight_decay=1.0e-6),
        ),
        scheduler=SchedulerConfig(
            name="cosine_annealing",
            kwargs=dict(T_max=100000000, eta_min=1e-6),
        ),
        method=SFTConfig(
            name="sftconfig",
            gen_kwargs=dict(max_new_tokens=128, top_k=20, top_p=1.0, do_sample=True),
        ),
    )

    if hparams:
        config = TRLConfig.update(config, hparams)

    return config
