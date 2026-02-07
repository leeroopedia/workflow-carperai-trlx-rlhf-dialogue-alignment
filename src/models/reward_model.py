"""
Reward model for scoring dialogue quality.

Provides both a local GPU-based reward model (GPT-J architecture with a
scalar value head) and an optional Triton Inference Server client for
scalable multi-node deployment.

The reward model is used during PPO training as the reward function and
during SFT/ILQL evaluation as the metric function.
"""

import logging
import math
import os
from typing import Callable, List, Optional, Union

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


class RewardModel(nn.Module):
    """GPT-J-based reward model with a linear value head.

    Extracts the hidden state at the EOS token position and projects it
    to a scalar reward via a learned linear layer.

    Args:
        checkpoint_path: HuggingFace model path for the base architecture.
        eos_token_id: Token ID used to locate the end of each sequence.
    """

    def __init__(self, checkpoint_path: str, eos_token_id: int) -> None:
        super().__init__()
        model = AutoModelForCausalLM.from_pretrained(checkpoint_path)
        self.transformer = model.transformer
        self.v_head = nn.Linear(model.config.n_embd, 1, bias=False)
        self.eos_token_id = eos_token_id

    def forward(self, input_ids: torch.LongTensor) -> torch.FloatTensor:
        """Compute scalar rewards for each sequence in the batch.

        Args:
            input_ids: Token IDs of shape (batch_size, seq_length).

        Returns:
            Tensor of scalar rewards with shape (batch_size,).
        """
        states = self.transformer(input_ids)[0]
        rewards = self.v_head(states).squeeze(-1)
        ends = torch.argmax(
            (input_ids == self.eos_token_id).float(), dim=1
        ).view(-1, 1)
        returns = torch.gather(rewards, 1, ends).squeeze(-1)
        return returns


def create_reward_fn(
    reward_model_path: str = "EleutherAI/gpt-j-6B",
    reward_checkpoint: str = "Dahoas/gptj-rm-static",
    reward_checkpoint_revision: str = "676bfd4d",
    reward_batch_size: int = 48,
    delta_reward: bool = True,
    triton_host: Optional[str] = None,
) -> Union[Callable[..., List[float]], bool]:
    """Factory that creates a reward function for PPO training or evaluation.

    Supports two deployment modes:
    1. **Local GPU**: Loads the reward model onto the last available CUDA device.
    2. **Triton server**: Connects to a Triton Inference Server for scalable
       reward computation (set via ``triton_host`` or the ``TRITON_HOST`` env var).

    On non-zero distributed ranks, returns ``True`` as a sentinel indicating
    the trainer should wait for rank 0 to broadcast reward scores.

    Args:
        reward_model_path: Base model architecture path (e.g. ``"EleutherAI/gpt-j-6B"``).
        reward_checkpoint: HuggingFace Hub repo with reward model weights.
        reward_checkpoint_revision: Git revision for the checkpoint download.
        reward_batch_size: Micro-batch size for reward computation.
        delta_reward: If True, return improvement over original response reward.
        triton_host: Triton server URL in ``"host:port/model_name"`` format.

    Returns:
        A callable ``reward_fn(samples, prompts, original_output, **kwargs)``
        returning a list of float rewards, or ``True`` on non-zero ranks.
    """
    from huggingface_hub import snapshot_download

    reward_tokenizer = AutoTokenizer.from_pretrained("gpt2")
    reward_tokenizer.pad_token = reward_tokenizer.eos_token
    reward_tokenizer.truncation_side = "left"

    triton_host = triton_host or os.environ.get("TRITON_HOST")

    if triton_host:
        logger.info("Using Triton Inference Server at %s for reward model.", triton_host)
        import tritonclient.grpc as client_util
        from tritonclient.utils import np_to_triton_dtype

        triton_url, triton_model = triton_host.split("/")
        client = client_util.InferenceServerClient(url=triton_url, verbose=False)

        def _prepare_tensor(name: str, data: np.ndarray):
            t = client_util.InferInput(name, data.shape, np_to_triton_dtype(data.dtype))
            t.set_data_from_numpy(data)
            return t

        def reward_fn(
            samples: List[str],
            prompts: List[str],
            outputs: List[str],
            **kwargs,
        ) -> List[float]:
            samples = [s + reward_tokenizer.eos_token for s in samples]
            encoded = reward_tokenizer(samples, padding=True, max_length=1024)

            mbs = 24
            out: List[float] = []
            for i in range(math.ceil(len(samples) / mbs)):
                batch_ixs = slice(i * mbs, (i + 1) * mbs)
                input_ids = np.array(encoded.input_ids[batch_ixs], dtype=np.int32)
                result = client.infer(triton_model, [_prepare_tensor("input_ids", input_ids)])
                rewards = result.as_numpy("rewards")
                out.extend(rewards.tolist())
            return out

    elif os.environ.get("RANK", "0") == "0":
        logger.info("Loading local reward model from '%s'...", reward_checkpoint)

        reward_model = RewardModel(reward_model_path, reward_tokenizer.eos_token_id)
        directory = snapshot_download(reward_checkpoint, revision=reward_checkpoint_revision)

        checkpoint_file = None
        for fpath in os.listdir(directory):
            if fpath.endswith(".pt") or fpath.endswith(".bin"):
                checkpoint_file = os.path.join(directory, fpath)
                break

        if checkpoint_file is None:
            raise FileNotFoundError(
                f"No .pt or .bin checkpoint found in {directory}"
            )

        reward_model.load_state_dict(torch.load(checkpoint_file), strict=False)
        reward_model.eval()
        reward_model.requires_grad_(False)
        reward_device = torch.cuda.device_count() - 1
        reward_model = reward_model.half().to(reward_device)
        logger.info("Reward model loaded on device %d.", reward_device)

        def _get_reward(samples: List[str]) -> torch.Tensor:
            encoded = reward_tokenizer(
                samples,
                padding=True,
                truncation=True,
                max_length=reward_tokenizer.max_len_single_sentence,
                return_tensors="pt",
            ).to(reward_device)

            out = []
            for i in range(math.ceil(len(samples) / reward_batch_size)):
                batch_ixs = slice(i * reward_batch_size, (i + 1) * reward_batch_size)
                input_ids = encoded.input_ids[batch_ixs]
                rewards = reward_model(input_ids)
                out.extend(rewards)
            return torch.hstack(out)

        def reward_fn(
            samples: List[str],
            prompts: List[str],
            original_output: List[str],
            **kwargs,
        ) -> torch.Tensor:
            samples = [s + reward_tokenizer.eos_token for s in samples]
            rewards = _get_reward(samples)

            if not delta_reward:
                return rewards

            original_samples = [
                p + o + reward_tokenizer.eos_token
                for p, o in zip(prompts, original_output)
            ]
            original_rewards = _get_reward(original_samples)
            return rewards - original_rewards

    else:
        logger.info("Non-zero rank detected; using dummy reward function.")
        reward_fn = True  # type: ignore[assignment]

    return reward_fn
