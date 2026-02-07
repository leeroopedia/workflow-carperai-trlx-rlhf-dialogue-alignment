#!/usr/bin/env python3
"""
Train a dialogue model using ILQL (Implicit Language Q-Learning) on the
Anthropic HH-RLHF dataset.

ILQL is an offline RL method that learns from preference-labeled dialogue
pairs without generating new responses during training. It uses both chosen
(reward=+1) and rejected (reward=-1) data, making it more data-efficient
than SFT.

Usage:
    python scripts/train_ilql.py
    python scripts/train_ilql.py --config-name 125M
    python scripts/train_ilql.py --hparams '{"train": {"batch_size": 8}}'

    # Multi-GPU with accelerate
    accelerate launch --num_processes 7 \\
        --config_file configs/accelerate/zero2-bf16.yaml \\
        scripts/train_ilql.py --config-name 1B
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import trlx

from src.data.dataset import load_hh_dataset_for_ilql
from src.models.reward_model import create_reward_fn
from src.training.configs import build_ilql_config
from src.utils.helpers import STOP_SEQUENCES

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a dialogue model with ILQL on Anthropic HH-RLHF.",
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
        default="Dahoas/full-hh-rlhf",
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

    logger.info("Building ILQL configuration (scale=%s)...", args.config_name or "default")
    config = build_ilql_config(config_name=args.config_name, hparams=hparams)

    logger.info("Loading HH-RLHF dataset for ILQL...")
    samples, rewards, eval_prompts = load_hh_dataset_for_ilql(
        dataset_name=args.dataset,
        num_eval_prompts=args.num_eval_prompts,
    )

    logger.info("Initializing reward model for evaluation metrics...")
    reward_fn = create_reward_fn()

    logger.info("Starting ILQL training...")
    trlx.train(
        samples=samples,
        rewards=rewards,
        config=config,
        eval_prompts=eval_prompts,
        metric_fn=lambda **kwargs: {"reward": reward_fn(**kwargs)},
        stop_sequences=STOP_SEQUENCES,
    )
    logger.info("ILQL training completed.")


if __name__ == "__main__":
    main()
