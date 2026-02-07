#!/usr/bin/env python3
"""
Convert a reward model checkpoint for deployment on Triton Inference Server.

This script loads a reward model from the HuggingFace Hub or a local
directory, traces it with TorchScript, and saves it in the Triton model
store format.

Usage:
    python scripts/export_to_triton.py \\
        --base-model EleutherAI/gpt-j-6B \\
        --checkpoint Dahoas/gptj-rm-static \\
        --revision 676bfd4d

    python scripts/export_to_triton.py \\
        --base-model EleutherAI/gpt-j-6B \\
        --checkpoint /path/to/local/checkpoint
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from string import Template

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from src.models.reward_model import RewardModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

TRITON_CONFIG_TEMPLATE = """name: "${model_name}"
platform: "pytorch_libtorch"
max_batch_size: 64
input [
  {
    name: "input_ids"
    data_type: TYPE_INT32
    dims: [ -1 ]
  }
]
output [
  {
    name: "rewards"
    data_type: TYPE_FP32
    dims: [ 1 ]
  }
]
"""


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export reward model for Triton Inference Server.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--base-model",
        type=str,
        required=True,
        help="HuggingFace model path for the base architecture.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to a local directory or HF Hub repo with reward model weights.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        help="Optional git revision for the HF Hub checkpoint.",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="CUDA device index for tracing.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="model_store",
        help="Root directory for the Triton model store.",
    )
    args = parser.parse_args()

    model_name = args.checkpoint.split("/")[-1]
    device = torch.device(args.device)

    logger.info("Loading tokenizer from %s...", args.base_model)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)

    logger.info("Loading reward model architecture from %s...", args.base_model)
    model = RewardModel(args.base_model, tokenizer.eos_token_id)

    if os.path.isdir(args.checkpoint):
        directory = args.checkpoint
    else:
        logger.info("Downloading checkpoint from %s...", args.checkpoint)
        directory = snapshot_download(args.checkpoint, revision=args.revision)

    checkpoint_file = None
    for fpath in os.listdir(directory):
        if fpath.endswith(".pt") or fpath.endswith(".bin"):
            checkpoint_file = os.path.join(directory, fpath)
            break

    if checkpoint_file is None:
        raise FileNotFoundError(f"No .pt or .bin checkpoint found in {directory}")

    logger.info("Loading weights from %s...", checkpoint_file)
    model.load_state_dict(torch.load(checkpoint_file))
    model.eval()
    model.requires_grad_(False)
    model = model.half().to(device)

    # Verify the model works
    test_input = tokenizer("reward model verification", return_tensors="pt").to(device)
    test_output = model(test_input.input_ids)
    logger.info("Model verification score: %s", test_output.item())

    # Trace and save
    logger.info("Tracing model with TorchScript...")
    traced = torch.jit.trace(model, test_input.input_ids)

    output_path = Path(args.output_dir) / model_name / "1"
    output_path.mkdir(parents=True, exist_ok=True)
    traced.save(str(output_path / "traced-model.pt"))
    logger.info("Saved traced model to %s", output_path / "traced-model.pt")

    # Write Triton config
    config = Template(TRITON_CONFIG_TEMPLATE).substitute(model_name=model_name)
    config_path = Path(args.output_dir) / model_name / "config.pbtxt"
    with open(config_path, "w") as f:
        f.write(config)
    logger.info("Saved Triton config to %s", config_path)

    logger.info("Export completed. Start Triton with: tritonserver --model-repository=%s", args.output_dir)


if __name__ == "__main__":
    main()
