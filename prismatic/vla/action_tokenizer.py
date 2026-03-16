"""Utilities for mapping continuous actions to discrete text tokens."""

from typing import Iterable, List, Sequence, Union

import numpy as np
from transformers import PreTrainedTokenizerBase


def build_action_special_tokens(n_bins: int = 256) -> List[str]:
    return [f"<ACTION_{idx:03d}>" for idx in range(n_bins)]


def ensure_action_special_tokens(tokenizer: PreTrainedTokenizerBase, n_bins: int = 256) -> List[str]:
    action_tokens = build_action_special_tokens(n_bins)
    vocab = tokenizer.get_vocab()
    missing = [token for token in action_tokens if token not in vocab]
    if missing:
        tokenizer.add_special_tokens({"additional_special_tokens": missing})
    return action_tokens


class ActionTokenizer:
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        bins: int = 256,
        min_action: int = -1,
        max_action: int = 1,
        action_token_strings: Sequence[str] | None = None,
    ) -> None:
        """
        Discretizes continuous robot actions into N bins per dimension and maps to the least used tokens.

        NOTE =>> by default, assumes a BPE-style tokenizer akin to the LlamaTokenizer, where *the least used tokens*
                 appear at the end of the vocabulary!

        :param tokenizer: Base LLM/VLM tokenizer to extend.
        :param bins: Number of bins for each continuous value; we'll adopt a uniform binning strategy.
        :param min_action: Minimum action value (for clipping, setting lower bound on bin interval).
        :param max_action: Maximum action value (for clipping, setting upper bound on bin interval).
        """
        self.tokenizer, self.n_bins, self.min_action, self.max_action = tokenizer, bins, min_action, max_action

        # Create Uniform Bins + Compute Bin Centers
        self.bins = np.linspace(min_action, max_action, self.n_bins)
        self.bin_centers = (self.bins[:-1] + self.bins[1:]) / 2.0

        self.action_token_strings = list(action_token_strings) if action_token_strings is not None else None
        self.use_special_tokens = self.action_token_strings is not None
        if self.use_special_tokens:
            self.action_token_ids = np.asarray(
                [self.tokenizer.convert_tokens_to_ids(token) for token in self.action_token_strings], dtype=np.int64
            )
            if np.any(self.action_token_ids < 0):
                raise ValueError("Action special tokens must exist in the tokenizer before ActionTokenizer is created.")
            self.action_token_begin_idx = int(self.action_token_ids.min())
            self._id_to_bin = {int(token_id): idx for idx, token_id in enumerate(self.action_token_ids)}
        else:
            # [Contract] Assumes we're overwriting the final `n_bins` tokens of the vocabulary.
            self.action_token_begin_idx = int(self.tokenizer.vocab_size - (self.n_bins + 1))
            self.action_token_ids = np.arange(self.tokenizer.vocab_size - 1, self.tokenizer.vocab_size - 1 - bins, -1)
            self._id_to_bin = {int(token_id): idx for idx, token_id in enumerate(self.action_token_ids)}

    def __call__(self, action: np.ndarray) -> Union[str, List[str]]:
        """Clip and bin actions, returning text made of action tokens."""
        action = np.clip(action, a_min=float(self.min_action), a_max=float(self.max_action))
        discretized_action = np.digitize(action, self.bins)
        token_positions = np.clip(discretized_action - 1, a_min=0, a_max=self.n_bins - 1)

        # Handle single element vs. batch
        if len(token_positions.shape) == 1:
            token_ids = [int(self.action_token_ids[idx]) for idx in token_positions.tolist()]
            return " ".join(self.tokenizer.convert_ids_to_tokens(token_ids))

        batch_token_ids = [[int(self.action_token_ids[idx]) for idx in row.tolist()] for row in token_positions]
        return [" ".join(self.tokenizer.convert_ids_to_tokens(token_ids)) for token_ids in batch_token_ids]

    def decode_token_ids_to_actions(self, action_token_ids: np.ndarray) -> np.ndarray:
        """
        Returns continuous actions for discrete action token IDs.

        NOTE =>> Because of the way the actions are discretized w.r.t. the bins (and not the bin centers), the
                 digitization returns bin indices between [1, # bins], inclusive, when there are actually only
                 (# bins - 1) bin intervals.

                 Therefore, if the digitization returns the last possible index, we map this to the last bin interval.

        EXAMPLE =>> Let's say self._bins has 256 values. Then self._bin_centers has 255 values. Digitization returns
                    indices between [1, 256]. We subtract 1 from all indices so that they are between [0, 255]. There
                    is still one index (i==255) that would cause an out-of-bounds error if used to index into
                    self._bin_centers. Therefore, if i==255, we subtract 1 from it so that it just becomes the index of
                    the last bin center. We implement this simply via clipping between [0, 255 - 1].
        """
        flat_token_ids = np.asarray(action_token_ids).reshape(-1)
        discretized_actions = np.asarray([self._id_to_bin.get(int(token_id), 0) for token_id in flat_token_ids])
        discretized_actions = np.clip(discretized_actions, a_min=0, a_max=self.bin_centers.shape[0] - 1)

        return self.bin_centers[discretized_actions]

    def is_action_token_id(self, token_id: int) -> bool:
        return int(token_id) in self._id_to_bin

    def action_token_mask(self, token_ids: np.ndarray) -> np.ndarray:
        flat_token_ids = np.asarray(token_ids).reshape(-1)
        mask = np.asarray([self.is_action_token_id(int(token_id)) for token_id in flat_token_ids], dtype=bool)
        return mask.reshape(np.asarray(token_ids).shape)

    def extract_action_token_ids(self, token_ids: Iterable[int], action_dim: int) -> np.ndarray:
        filtered = [int(token_id) for token_id in token_ids if self.is_action_token_id(int(token_id))]
        if len(filtered) < action_dim:
            raise ValueError(
                f"Expected at least {action_dim} action tokens in generated sequence, but only found {len(filtered)}."
            )
        return np.asarray(filtered[:action_dim], dtype=np.int64)

    @property
    def vocab_size(self) -> int:
        return self.n_bins
