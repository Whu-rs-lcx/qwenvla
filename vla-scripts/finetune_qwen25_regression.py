"""
finetune_qwen25_regression.py

Parameter-efficient fine-tuning for a native Qwen2.5-VL-3B-Instruct policy
with a continuous action regression head.

This script is intentionally parallel to `vla-scripts/finetune.py` so the
legacy OpenVLA training path stays untouched.
"""

import gc
import importlib.util
import json
import os
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import draccus
import torch
import torch.distributed as dist
import tqdm
from accelerate import PartialState
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoProcessor, BitsAndBytesConfig

import wandb
from prismatic.models.vlas import Qwen25VLRegressionPolicy
from prismatic.util import QWEN25_VL_3B_REGRESSION_FAMILY, validate_qwen25_runtime
from prismatic.util.data_utils import PaddedCollatorForActionRegression
from prismatic.vla.datasets import Qwen25VLActionRegressionTransform, RLDSDataset
from prismatic.vla.datasets.rlds.utils.data_utils import save_dataset_statistics

# Sane Defaults
os.environ["TOKENIZERS_PARALLELISM"] = "false"


@dataclass
class FinetuneQwen25Config:
    model_family: str = QWEN25_VL_3B_REGRESSION_FAMILY
    base_model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct"

    data_root_dir: Path = Path("datasets/open-x-embodiment")
    dataset_name: str = "bridge_orig"
    run_root_dir: Path = Path("runs")
    adapter_tmp_dir: Path = Path("adapter-tmp")

    batch_size: int = 4
    max_steps: int = 200_000
    save_steps: int = 5000
    learning_rate: float = 2e-4
    grad_accumulation_steps: int = 1
    image_aug: bool = False
    shuffle_buffer_size: int = 100_000
    image_resize_size: int = 224

    use_lora: bool = True
    lora_rank: int = 32
    lora_dropout: float = 0.0
    use_quantization: bool = False
    use_flash_attention: bool = True
    regression_loss: str = "huber"

    wandb_project: str = "openvla-qwen25"
    wandb_entity: str = "stanford-voltron"
    run_id_note: Optional[str] = None


def _save_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def _move_batch_to_device(batch: dict, device_id: int) -> dict:
    moved = {}
    for key, value in batch.items():
        if hasattr(value, "to"):
            moved[key] = value.to(device_id)
        else:
            moved[key] = value
    return moved


def _resolve_attn_implementation(use_flash_attention: bool) -> str:
    if not use_flash_attention:
        return "eager"
    if importlib.util.find_spec("flash_attn") is None:
        print("[Warning] `flash_attn` is not installed; falling back to eager attention.")
        return "eager"
    return "flash_attention_2"


@draccus.wrap()
def finetune_qwen25(cfg: FinetuneQwen25Config) -> None:
    validate_qwen25_runtime(context="vla-scripts/finetune_qwen25_regression.py")

    # Runtime-only imports so the legacy OpenVLA env can still import this file.
    from transformers import AutoModelForImageTextToText

    print(f"Fine-tuning `{cfg.base_model_id}` on `{cfg.dataset_name}` with regression head")

    assert torch.cuda.is_available(), "Fine-tuning assumes at least one GPU is available!"
    distributed_state = PartialState()
    torch.cuda.set_device(device_id := distributed_state.local_process_index)
    torch.cuda.empty_cache()

    exp_id = (
        f"qwen25-vl-3b-regression+{cfg.dataset_name}"
        f"+b{cfg.batch_size * cfg.grad_accumulation_steps}"
        f"+lr-{cfg.learning_rate}"
    )
    if cfg.use_lora:
        exp_id += f"+lora-r{cfg.lora_rank}+dropout-{cfg.lora_dropout}"
    if cfg.use_quantization:
        exp_id += "+q-4bit"
    if cfg.run_id_note is not None:
        exp_id += f"--{cfg.run_id_note}"
    if cfg.image_aug:
        exp_id += "--image_aug"

    run_dir, adapter_dir = cfg.run_root_dir / exp_id, cfg.adapter_tmp_dir / exp_id
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(adapter_dir, exist_ok=True)

    quantization_config = None
    if cfg.use_quantization:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )

    processor = AutoProcessor.from_pretrained(cfg.base_model_id, trust_remote_code=True)
    attn_implementation = _resolve_attn_implementation(cfg.use_flash_attention)
    base_model = AutoModelForImageTextToText.from_pretrained(
        cfg.base_model_id,
        torch_dtype=torch.bfloat16,
        quantization_config=quantization_config,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        device_map={"": device_id} if cfg.use_quantization else None,
        attn_implementation=attn_implementation,
    )

    if cfg.use_quantization:
        base_model = prepare_model_for_kbit_training(base_model)
        for buf in base_model.buffers():
            if buf.device.type == "cpu":
                buf.data = buf.data.to(device_id)
    else:
        base_model = base_model.to(device_id)

    resume_step = 0
    step_file = adapter_dir / "training_step.txt"
    action_head_file = adapter_dir / "action_head.pt"

    if cfg.use_lora:
        if (adapter_dir / "adapter_config.json").exists():
            if distributed_state.is_main_process:
                print(f"[Resume] Found existing adapter at {adapter_dir}, loading...")
            base_model = PeftModel.from_pretrained(
                base_model, str(adapter_dir), is_trainable=True, torch_device=f"cuda:{device_id}"
            )
            if step_file.exists():
                resume_step = int(step_file.read_text().strip())
        else:
            lora_config = LoraConfig(
                r=cfg.lora_rank,
                lora_alpha=min(cfg.lora_rank, 16),
                lora_dropout=cfg.lora_dropout,
                target_modules="all-linear",
                init_lora_weights="gaussian",
            )
            base_model = get_peft_model(base_model, lora_config)
            base_model.print_trainable_parameters()

    policy = Qwen25VLRegressionPolicy(
        model=base_model,
        processor=processor,
        action_dim=7,
        regression_loss=cfg.regression_loss,
    )
    if action_head_file.exists():
        policy.action_head.load_state_dict(torch.load(action_head_file, map_location="cpu"))
    policy = policy.to(device_id)

    policy = DDP(
        policy,
        device_ids=[device_id],
        find_unused_parameters=True,
        gradient_as_bucket_view=True,
        broadcast_buffers=not cfg.use_quantization,
    )
    if cfg.use_quantization:
        policy._set_static_graph()

    trainable_params = [param for param in policy.parameters() if param.requires_grad]
    optimizer = AdamW(trainable_params, lr=cfg.learning_rate)

    batch_transform = Qwen25VLActionRegressionTransform()
    qwen_dataset = RLDSDataset(
        cfg.data_root_dir,
        cfg.dataset_name,
        batch_transform,
        resize_resolution=(cfg.image_resize_size, cfg.image_resize_size),
        shuffle_buffer_size=cfg.shuffle_buffer_size,
        image_aug=cfg.image_aug,
    )

    if distributed_state.is_main_process:
        save_dataset_statistics(qwen_dataset.dataset_statistics, run_dir)
        save_dataset_statistics(qwen_dataset.dataset_statistics, adapter_dir)
        metadata = {
            "model_family": cfg.model_family,
            "base_model_id": cfg.base_model_id,
            "action_dim": 7,
            "regression_loss": cfg.regression_loss,
            "image_resize_size": cfg.image_resize_size,
        }
        _save_json(metadata, run_dir / "qwen25_regression_config.json")
        _save_json(metadata, adapter_dir / "qwen25_regression_config.json")

    collator = PaddedCollatorForActionRegression(processor=processor)
    dataloader = DataLoader(
        qwen_dataset,
        batch_size=cfg.batch_size,
        sampler=None,
        collate_fn=collator,
        num_workers=0,
    )

    if distributed_state.is_main_process:
        wandb.init(entity=cfg.wandb_entity, project=cfg.wandb_project, name=f"ft+{exp_id}")

    recent_losses = deque(maxlen=cfg.grad_accumulation_steps)
    recent_l1_losses = deque(maxlen=cfg.grad_accumulation_steps)
    recent_mse_losses = deque(maxlen=cfg.grad_accumulation_steps)

    batches_to_skip = resume_step * cfg.grad_accumulation_steps
    skip_progress = None
    if resume_step > 0:
        skip_progress = tqdm.tqdm(
            total=batches_to_skip,
            desc="[Resume] Skipping",
            leave=False,
            disable=not distributed_state.is_main_process,
        )

    with tqdm.tqdm(
        total=cfg.max_steps,
        initial=resume_step,
        leave=False,
        disable=not distributed_state.is_main_process,
    ) as progress:
        policy.train()
        optimizer.zero_grad()
        for batch_idx, batch in enumerate(dataloader):
            if batch_idx < batches_to_skip:
                if skip_progress is not None:
                    skip_progress.update(1)
                    if batch_idx + 1 == batches_to_skip:
                        skip_progress.close()
                        skip_progress = None
                continue

            batch = _move_batch_to_device(batch, device_id)
            actions = batch.pop("actions")
            batch.pop("dataset_names", None)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = policy(actions=actions, **batch)
                loss = output.loss

            normalized_loss = loss / cfg.grad_accumulation_steps
            normalized_loss.backward()

            with torch.no_grad():
                pred = output.predicted_actions.detach()
                action_l1 = torch.nn.functional.l1_loss(pred, actions).item()
                action_mse = torch.nn.functional.mse_loss(pred, actions).item()

            recent_losses.append(loss.item())
            recent_l1_losses.append(action_l1)
            recent_mse_losses.append(action_mse)

            gradient_step_idx = batch_idx // cfg.grad_accumulation_steps
            if distributed_state.is_main_process and gradient_step_idx % 10 == 0:
                wandb.log(
                    {
                        "train_loss": sum(recent_losses) / len(recent_losses),
                        "action_l1": sum(recent_l1_losses) / len(recent_l1_losses),
                        "action_mse": sum(recent_mse_losses) / len(recent_mse_losses),
                    },
                    step=gradient_step_idx,
                )

            if (batch_idx + 1) % cfg.grad_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
                progress.update()

            if gradient_step_idx > 0 and gradient_step_idx % cfg.save_steps == 0:
                if distributed_state.is_main_process:
                    print(f"Saving checkpoint for step {gradient_step_idx}")
                    processor.save_pretrained(run_dir)
                    torch.save(policy.module.action_head.state_dict(), action_head_file)
                    if cfg.use_lora:
                        policy.module.model.save_pretrained(adapter_dir)
                        step_file.write_text(str(gradient_step_idx))
                    else:
                        policy.module.model.save_pretrained(run_dir / "base_model")
                        (run_dir / "training_step.txt").write_text(str(gradient_step_idx))

                dist.barrier()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if gradient_step_idx == cfg.max_steps:
                print(f"Max step {cfg.max_steps} reached! Stopping training...")
                break


if __name__ == "__main__":
    finetune_qwen25()
