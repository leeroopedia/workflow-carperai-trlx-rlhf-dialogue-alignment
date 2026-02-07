"""Tests for data preprocessing utilities."""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import _ilql_preprocess
from src.utils.helpers import STOP_SEQUENCES


def test_ilql_preprocess():
    sample = {
        "prompt": "Human: Hello\n\nAssistant:",
        "chosen": " Hi there!",
        "rejected": " Go away.",
    }
    result = _ilql_preprocess(sample)
    assert len(result["prompt_output"]) == 2
    assert result["reward"] == [1, -1]
    assert result["prompt_output"][0] == ["Human: Hello\n\nAssistant:", " Hi there!"]
    assert result["prompt_output"][1] == ["Human: Hello\n\nAssistant:", " Go away."]


def test_stop_sequences():
    assert "Human:" in STOP_SEQUENCES
    assert "Assistant:" in STOP_SEQUENCES
    assert len(STOP_SEQUENCES) == 4
