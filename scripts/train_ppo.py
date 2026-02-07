#!/usr/bin/env python3
"""
Train a dialogue model using PPO (Proximal Policy Optimization) on the
Anthropic HH-RLHF dataset.

PPO is an online RL method that generates new responses and optimizes them
against a reward model. It can exceed the quality ceiling of the training
data but requires a live reward model during training.

Usage:
    python scripts/train_ppo.py
    python scripts/train_ppo.py --config-name 125M
    python scripts/train_ppo.py --hparams '{"train": {"batch_size": 8}}'

    # Multi-GPU with accelerate
    accelerate launch --num_processes 7 \\
        --config_file configs/accelerate/zero2-bf16.yaml \\
        scripts/train_ppo.py --config-name 125M
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import trlx

from src.data.dataset import load_hh_dataset_for_ppo
from src.models.reward_model import create_reward_fn
from src.training.configs import build_ppo_config
from src.utils.helpers import STOP_SEQUENCES

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a dialogue model with PPO on Anthropic HH-RLHF.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config-name",
        type=str,
        default=None,
        choices=["125M", "1B", "6B", "20B"],
        help="Model scale preset. Defaults to GPT-J-6B if not specified.",
    )
    parser.add_argument(
        "--hparams",
        type=str,
        default="{}",
        help="JSON string of hyperparameter overrides.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="Dahoas/rm-static",
        help="HuggingFace dataset identifier for training data.",
    )
    parser.add_argument(
        "--num-eval-prompts",
        type=int,
        default=280,
        help="Number of test-set prompts for evaluation.",
    )
    args = parser.parse_args()

    hparams = json.loads(args.hparams)

    logger.info("Building PPO configuration (scale=%s)...", args.config_name or "default")
    config = build_ppo_config(config_name=args.config_name, hparams=hparams)

    logger.info("Loading HH-RLHF dataset for PPO...")
    train_prompts, eval_prompts = load_hh_dataset_for_ppo(
        dataset_name=args.dataset,
        num_eval_prompts=args.num_eval_prompts,
    )

    logger.info("Initializing reward model...")
    reward_fn = create_reward_fn()

    logger.info("Starting PPO training...")
    trlx.train(
        prompts=train_prompts,
        eval_prompts=eval_prompts,
        reward_fn=reward_fn,
        config=config,
        stop_sequences=STOP_SEQUENCES,
    )
    logger.info("PPO training completed.")


if __name__ == "__main__":
    main()
