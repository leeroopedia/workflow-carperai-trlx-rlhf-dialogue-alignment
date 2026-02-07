"""
Dataset loading and preprocessing for the Anthropic HH-RLHF dialogue alignment task.

Supports three data formats corresponding to the three training methods:
- PPO: prompts with original outputs for delta-reward computation
- ILQL: prompt-completion pairs with binary (+1/-1) reward labels
- SFT: concatenated prompt + chosen response as training samples
"""

import logging
from itertools import islice
from typing import Any, Dict, List, Tuple

from datasets import load_dataset

logger = logging.getLogger(__name__)


def load_hh_dataset_for_ppo(
    dataset_name: str = "Dahoas/rm-static",
    num_eval_prompts: int = 280,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Load HH-RLHF data formatted for PPO training.

    For PPO, each sample is a dict with the prompt text and the original chosen
    output. The original output is used to compute delta rewards (improvement
    over the baseline response).

    Args:
        dataset_name: HuggingFace dataset identifier.
        num_eval_prompts: Number of test-set prompts to use for evaluation.

    Returns:
        Tuple of (train_prompts, eval_prompts) where each element is a list
        of dicts with keys ``"prompt"`` and ``"original_output"``.
    """
    logger.info("Loading dataset '%s' for PPO training...", dataset_name)
    dataset = load_dataset(dataset_name)

    train_prompts = [
        {"prompt": x["prompt"], "original_output": x["chosen"]}
        for x in dataset["train"]
    ]
    eval_prompts = [
        {"prompt": x["prompt"], "original_output": x["chosen"]}
        for x in islice(dataset["test"], num_eval_prompts)
    ]

    logger.info(
        "Loaded %d training prompts and %d eval prompts for PPO.",
        len(train_prompts),
        len(eval_prompts),
    )
    return train_prompts, eval_prompts


def _ilql_preprocess(sample: Dict[str, Any]) -> Dict[str, Any]:
    """Map a single HH-RLHF example to ILQL format with chosen/rejected pairs."""
    sample["prompt_output"] = [
        [sample["prompt"], sample["chosen"]],
        [sample["prompt"], sample["rejected"]],
    ]
    sample["reward"] = [1, -1]
    return sample


def load_hh_dataset_for_ilql(
    dataset_name: str = "Dahoas/full-hh-rlhf",
    num_eval_prompts: int = 280,
) -> Tuple[List[List[str]], List[int], List[Dict[str, str]]]:
    """Load HH-RLHF data formatted for ILQL training.

    For ILQL, each example produces two prompt-completion pairs: one for the
    chosen response (reward=+1) and one for the rejected response (reward=-1).

    Args:
        dataset_name: HuggingFace dataset identifier.
        num_eval_prompts: Number of test-set prompts for evaluation.

    Returns:
        Tuple of (samples, rewards, eval_prompts) where:
        - samples: List of [prompt, completion] pairs
        - rewards: List of integer rewards (+1 or -1)
        - eval_prompts: List of dicts for evaluation
    """
    logger.info("Loading dataset '%s' for ILQL training...", dataset_name)
    dataset = load_dataset(dataset_name).map(_ilql_preprocess)

    prompts_outputs = sum(dataset["train"]["prompt_output"], [])
    rewards = sum(dataset["train"]["reward"], [])
    eval_prompts = [
        {"prompt": x["prompt"], "original_output": x["chosen"]}
        for x in islice(dataset["test"], num_eval_prompts)
    ]

    logger.info(
        "Loaded %d ILQL samples (%d chosen, %d rejected) and %d eval prompts.",
        len(prompts_outputs),
        sum(1 for r in rewards if r == 1),
        sum(1 for r in rewards if r == -1),
        len(eval_prompts),
    )
    return prompts_outputs, rewards, eval_prompts


def load_hh_dataset_for_sft(
    dataset_name: str = "Dahoas/full-hh-rlhf",
    num_eval_prompts: int = 280,
) -> Tuple[List[str], List[str]]:
    """Load HH-RLHF data formatted for SFT training.

    For SFT, each sample is the concatenation of the prompt and the chosen
    (preferred) assistant response.

    Args:
        dataset_name: HuggingFace dataset identifier.
        num_eval_prompts: Number of test-set prompts for evaluation.

    Returns:
        Tuple of (train_samples, eval_prompts) where:
        - train_samples: List of concatenated prompt + chosen response strings
        - eval_prompts: List of prompt strings for evaluation
    """
    logger.info("Loading dataset '%s' for SFT training...", dataset_name)
    dataset = load_dataset(dataset_name)

    train_samples = [
        x["prompt"] + x["chosen"] for x in dataset["train"]
    ]
    eval_prompts = [x["prompt"] for x in islice(dataset["test"], num_eval_prompts)]

    logger.info(
        "Loaded %d SFT training samples and %d eval prompts.",
        len(train_samples),
        len(eval_prompts),
    )
    return train_samples, eval_prompts
