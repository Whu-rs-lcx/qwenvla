"""Qwen2.5-VL policy wrapper that keeps the original OpenVLA action-token objective."""

from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image

from prismatic.vla.action_tokenizer import ActionTokenizer


class Qwen25VLOpenVLA(torch.nn.Module):
    def __init__(
        self,
        model: torch.nn.Module,
        processor,
        action_tokenizer: ActionTokenizer,
        norm_stats: Optional[Dict[str, Dict[str, Dict[str, Dict[str, List[float]]]]]] = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.processor = processor
        self.action_tokenizer = action_tokenizer
        self.norm_stats = norm_stats or {}

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @torch.inference_mode()
    def predict_action(
        self, image: Image, instruction: str, unnorm_key: Optional[str] = None, **generate_kwargs
    ) -> np.ndarray:
        prompt = f"What action should the robot take to {instruction.lower()}?"
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = self.processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in inputs.items()}

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.get_action_dim(unnorm_key),
                do_sample=False,
                **generate_kwargs,
            )

        prompt_length = inputs["input_ids"].shape[1]
        generated_action_ids = self.action_tokenizer.extract_action_token_ids(
            generated_ids[0, prompt_length:].tolist(),
            action_dim=self.get_action_dim(unnorm_key),
        )
        normalized_actions = self.action_tokenizer.decode_token_ids_to_actions(generated_action_ids)

        action_norm_stats = self.get_action_stats(unnorm_key)
        mask = action_norm_stats.get("mask", np.ones_like(action_norm_stats["q01"], dtype=bool))
        action_high, action_low = np.array(action_norm_stats["q99"]), np.array(action_norm_stats["q01"])
        actions = np.where(
            mask,
            0.5 * (normalized_actions + 1) * (action_high - action_low) + action_low,
            normalized_actions,
        )
        return actions

    @staticmethod
    def _check_unnorm_key(norm_stats: Dict, unnorm_key: Optional[str]) -> str:
        if unnorm_key is None:
            assert len(norm_stats) == 1, (
                "Your model was trained on more than one dataset, please pass `unnorm_key` explicitly. "
                f"Available keys: {norm_stats.keys()}"
            )
            unnorm_key = next(iter(norm_stats.keys()))

        assert unnorm_key in norm_stats, (
            "The requested `unnorm_key` is not available; "
            f"choose from: {norm_stats.keys()}"
        )
        return unnorm_key

    def get_action_dim(self, unnorm_key: Optional[str] = None) -> int:
        unnorm_key = self._check_unnorm_key(self.norm_stats, unnorm_key)
        return len(self.norm_stats[unnorm_key]["action"]["q01"])

    def get_action_stats(self, unnorm_key: Optional[str] = None) -> Dict:
        unnorm_key = self._check_unnorm_key(self.norm_stats, unnorm_key)
        return self.norm_stats[unnorm_key]["action"]
