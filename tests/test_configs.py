"""Tests for training configuration builders."""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.training.configs import build_ppo_config, build_ilql_config, build_sft_config


def test_build_ppo_config_default():
    config = build_ppo_config()
    assert config.train.trainer == "AcceleratePPOTrainer"
    assert config.train.seq_length == 1024
    assert config.model.model_path == "EleutherAI/gpt-j-6B"
    assert config.method.num_rollouts == 64


def test_build_ppo_config_125m():
    config = build_ppo_config(config_name="125M")
    assert config.train.batch_size == 32
    assert config.model.model_path == "Dahoas/pythia-125M-static-sft"
    assert config.method.num_rollouts == 128


def test_build_ppo_config_20b():
    config = build_ppo_config(config_name="20B")
    assert config.train.batch_size == 1
    assert config.train.seq_length == 512
    assert config.method.ppo_epochs == 2


def test_build_ilql_config_default():
    config = build_ilql_config()
    assert config.train.trainer == "AccelerateILQLTrainer"
    assert config.model.num_layers_unfrozen == -1
    assert config.method.two_qs is True


def test_build_ilql_config_1b():
    config = build_ilql_config(config_name="1B")
    assert config.train.batch_size == 8
    assert config.model.model_path == "EleutherAI/pythia-1.4b-deduped"


def test_build_sft_config_default():
    config = build_sft_config()
    assert config.train.trainer == "AccelerateSFTTrainer"
    assert config.model.num_layers_unfrozen == -1
    assert config.train.seq_length == 1024


def test_build_sft_config_with_hparams():
    config = build_sft_config(hparams={"train": {"batch_size": 16}})
    assert config.train.batch_size == 16
