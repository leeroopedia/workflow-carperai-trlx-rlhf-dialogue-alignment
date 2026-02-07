#!/usr/bin/env python3
"""
Train a dialogue model using SFT (Supervised Fine-Tuning) on the
Anthropic HH-RLHF dataset.

SFT trains on chosen (preferred) dialogue responses using standard
next-token prediction loss. It serves as both a baseline and a
warm-start for the other RLHF methods (ILQL and PPO).

Usage:
    python scripts/train_sft.py
    python scripts/train_sft.py --hparams '{"train": {"batch_size": 8}}'

    # Multi-GPU with accelerate
    accelerate launch --num_processes 7 \\
        --config_file configs/accelerate/zero2-bf16.yaml \\
        scripts/train_sft.py
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import trlx

from src.data.dataset import load_hh_dataset_for_sft
from src.models.reward_model import create_reward_fn
from src.training.configs import build_sft_config
from src.utils.helpers import STOP_SEQUENCES

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a dialogue model with SFT on Anthropic HH-RLHF.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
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

    logger.info("Building SFT configuration...")
    config = build_sft_config(hparams=hparams)

    logger.info("Loading HH-RLHF dataset for SFT...")
    train_samples, eval_prompts = load_hh_dataset_for_sft(
        dataset_name=args.dataset,
        num_eval_prompts=args.num_eval_prompts,
    )

    logger.info("Initializing reward model for evaluation metrics...")
    reward_fn = create_reward_fn()

    logger.info("Starting SFT training...")
    trlx.train(
        config=config,
        samples=train_samples,
        eval_prompts=eval_prompts,
        metric_fn=lambda **kwargs: {"reward": reward_fn(**kwargs)},
        stop_sequences=STOP_SEQUENCES,
    )
    logger.info("SFT training completed.")


if __name__ == "__main__":
    main()
