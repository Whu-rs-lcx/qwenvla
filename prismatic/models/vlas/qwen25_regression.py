"""
qwen25_regression.py

Native Qwen2.5-VL policy wrapper for scheme B:
    image + instruction -> continuous action regression

This class intentionally lives alongside OpenVLA instead of replacing it.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn as nn
from PIL import Image


@dataclass
class Qwen25VLActionRegressionOutput:
    loss: Optional[torch.Tensor] = None
    predicted_actions: Optional[torch.Tensor] = None
    hidden_states: Optional[tuple[torch.Tensor, ...]] = None


class Qwen25VLRegressionPolicy(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        processor,
        action_dim: int,
        norm_stats: Optional[Dict[str, Dict[str, Dict[str, List[float]]]]] = None,
        hidden_dim: Optional[int] = None,
        regression_loss: str = "huber",
    ) -> None:
        super().__init__()
        self.model = model
        self.processor = processor
        self.action_dim = action_dim
        self.norm_stats = norm_stats or {}

        resolved_hidden_dim = hidden_dim
        if resolved_hidden_dim is None:
            resolved_hidden_dim = getattr(model.config, "hidden_size", None)
        if resolved_hidden_dim is None and hasattr(model.config, "text_config"):
            resolved_hidden_dim = getattr(model.config.text_config, "hidden_size", None)
        if resolved_hidden_dim is None:
            raise ValueError("Unable to infer hidden size for Qwen2.5-VL regression head.")

        self.action_head = nn.Sequential(
            nn.Linear(resolved_hidden_dim, resolved_hidden_dim),
            nn.GELU(),
            nn.Linear(resolved_hidden_dim, action_dim),
        )

        if regression_loss == "l1":
            self.loss_fn = nn.L1Loss()
        elif regression_loss == "mse":
            self.loss_fn = nn.MSELoss()
        elif regression_loss == "huber":
            self.loss_fn = nn.HuberLoss(delta=1.0)
        else:
            raise ValueError(f"Unsupported regression_loss `{regression_loss}`")

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _select_action_features(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor]) -> torch.Tensor:
        if attention_mask is None:
            return hidden_states[:, -1, :]

        lengths = attention_mask.long().sum(dim=1).clamp(min=1) - 1
        batch_indices = torch.arange(hidden_states.shape[0], device=hidden_states.device)
        return hidden_states[batch_indices, lengths, :]

    def forward(self, *, actions: Optional[torch.Tensor] = None, **inputs) -> Qwen25VLActionRegressionOutput:
        outputs = self.model(**inputs, output_hidden_states=True, return_dict=True)
        last_hidden_state = outputs.hidden_states[-1]
        pooled_features = self._select_action_features(last_hidden_state, inputs.get("attention_mask"))
        predicted_actions = self.action_head(pooled_features)

        loss = None
        if actions is not None:
            loss = self.loss_fn(predicted_actions, actions.to(predicted_actions.device))

        return Qwen25VLActionRegressionOutput(
            loss=loss,
            predicted_actions=predicted_actions,
            hidden_states=outputs.hidden_states,
        )

    @staticmethod
    def _check_unnorm_key(norm_stats: Dict, unnorm_key: Optional[str]) -> str:
        if unnorm_key is None:
            assert len(norm_stats) == 1, (
                "Model contains action statistics for more than one dataset; "
                "pass `unnorm_key` explicitly to choose the correct one."
            )
            unnorm_key = next(iter(norm_stats.keys()))
        assert unnorm_key in norm_stats, f"`unnorm_key={unnorm_key}` missing from available stats: {norm_stats.keys()}"
        return unnorm_key

    def unnormalize_actions(self, normalized_actions: np.ndarray, unnorm_key: Optional[str]) -> np.ndarray:
        if not self.norm_stats:
            return normalized_actions

        unnorm_key = self._check_unnorm_key(self.norm_stats, unnorm_key)
        action_stats = self.norm_stats[unnorm_key]["action"]
        mask = action_stats.get("mask", np.ones_like(action_stats["q01"], dtype=bool))
        action_high, action_low = np.array(action_stats["q99"]), np.array(action_stats["q01"])
        return np.where(
            mask,
            0.5 * (normalized_actions + 1) * (action_high - action_low) + action_low,
            normalized_actions,
        )

    @torch.inference_mode()
    def predict_action(
        self,
        image: Union[Image.Image, np.ndarray],
        instruction: str,
        unnorm_key: Optional[str] = None,
    ) -> np.ndarray:
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image).convert("RGB")
        else:
            image = image.convert("RGB")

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
        inputs = {
            key: value.to(self.device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }
        output = self.forward(**inputs)
        normalized_actions = output.predicted_actions[0].detach().float().cpu().numpy()
        return self.unnormalize_actions(normalized_actions, unnorm_key=unnorm_key)
