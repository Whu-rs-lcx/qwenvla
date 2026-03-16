"""
finetune.py

Simple script for parameter-efficient fine-tuning of OpenVLA models loaded through the HuggingFace AutoClasses, using
HuggingFace PEFT library for low-rank adaptation (LoRA).

Notes & Benchmarks:
    - Requires PEFT (`pip install peft==0.11.1`)
    - LoRA fine-tuning (see parameters below -- no quantization, LoRA rank = 32, target_modules = all-linear):
        + One 48 GB GPU can fit a Batch Size of 12
        + One 80 GB GPU can fit a Batch Size of 24

Run with:
    - [Single Node Multi-GPU (= $K) ]: torchrun --standalone --nnodes 1 --nproc-per-node $K vla-scripts/finetune.py
    - [Override Config Values]: torchrun --standalone --nnodes 1 --nproc-per-node $K vla-scripts/finetune.py \
                                    --data_root_dir <PATH/TO/RLDS/DATASETS/DIRECTORY> \
                                    --dataset_name <DATASET_NAME> \
                                    --run_root_dir <PATH/TO/LOGS/DIR> \
                                    ...
"""

import gc
import importlib.util
import json
import os
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import draccus
import torch
import torch.distributed as dist
import tqdm
from accelerate import PartialState
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
from transformers.modeling_outputs import CausalLMOutputWithPast

import wandb
from prismatic.models.backbones.llm.prompting import PurePromptBuilder, VicunaV15ChatPromptBuilder
from prismatic.util.data_utils import PaddedCollatorForActionPrediction, PaddedCollatorForQwenActionPrediction
from prismatic.util.model_families import (
    OPENVLA_FAMILY,
    QWEN25_VL_3B_OPENVLA_FAMILY,
    QWEN25_VL_3B_REGRESSION_FAMILY,
    validate_model_family,
    validate_qwen25_runtime,
)
from prismatic.vla.action_tokenizer import ActionTokenizer, ensure_action_special_tokens
from prismatic.vla.datasets import Qwen25VLActionPredictionTransform, RLDSBatchTransform, RLDSDataset
from prismatic.vla.datasets.rlds.utils.data_utils import save_dataset_statistics


# Sane Defaults
os.environ["TOKENIZERS_PARALLELISM"] = "false"


# # === Utilities ===
# # fmt: off
# def create_vision_transform(vla: nn.Module, input_size: int) -> Callable[[Image.Image], torch.Tensor]:
#     """Gets image transform for the vision encoder."""
#     data_cfg = timm.data.resolve_model_data_config(vla.vision_backbone)
#     data_cfg["input_size"] = (3, input_size, input_size)
#     return timm.data.create_transform(
#         input_size=data_cfg["input_size"],
#         interpolation=data_cfg["interpolation"],
#         mean=data_cfg["mean"],
#         std=data_cfg["std"],
#         crop_pct=1.0,           # Set to 1.0 to disable cropping
#         crop_mode="center",     # Default crop mode --> no-op when `crop_pct == 1.0`
#         is_training=False,      # Disable image_aug when loading transform; handled by RLDS dataloader
#     )
#
# # fmt: on


def _set_module_trainable(module: torch.nn.Module | None, trainable: bool = True) -> None:
    if module is None:
        return
    for param in module.parameters():
        param.requires_grad = trainable


def configure_qwen25_sandwich_trainability(model: torch.nn.Module, distributed_state: PartialState) -> list[str]:
    trainable_groups = []

    for param in model.parameters():
        param.requires_grad = False

    # Token embedding matrix
    _set_module_trainable(model.model.language_model.embed_tokens, True)
    trainable_groups.append("model.language_model.embed_tokens")

    # Output projection for action-token logits
    _set_module_trainable(model.lm_head, True)
    trainable_groups.append("lm_head")

    # Vision encoder backbone
    _set_module_trainable(model.model.visual, True)
    trainable_groups.append("model.visual")

    # Connector / merger inside the vision tower
    merger = getattr(model.model.visual, "merger", None)
    _set_module_trainable(merger, True)
    if merger is not None:
        trainable_groups.append("model.visual.merger")

    # Final decoder block + final decoder norm
    _set_module_trainable(model.model.language_model.layers[-1], True)
    trainable_groups.append("model.language_model.layers[-1]")
    _set_module_trainable(getattr(model.model.language_model, "norm", None), True)
    trainable_groups.append("model.language_model.norm")

    if distributed_state.is_main_process:
        trainable_params = sum(param.numel() for param in model.parameters() if param.requires_grad)
        total_params = sum(param.numel() for param in model.parameters())
        pct = 100.0 * trainable_params / max(total_params, 1)
        print("[*] Enabled Qwen sandwich fine-tuning")
        print(f"[*] Trainable groups: {', '.join(trainable_groups)}")
        print(f"[*] Trainable params: {trainable_params:,} / {total_params:,} ({pct:.2f}%)")

    return trainable_groups


@dataclass
class FinetuneConfig:
    # fmt: off
    model_family: str = OPENVLA_FAMILY                            # < openvla | qwen2.5-vl-3b-openvla | qwen2.5-vl-3b-regression >
    vla_path: str = "openvla/openvla-7b"                            # Path to OpenVLA model (on HuggingFace Hub)

    # Directory Paths
    data_root_dir: Path = Path("datasets/open-x-embodiment")        # Path to Open-X dataset directory
    dataset_name: str = "droid_wipe"                                # Name of fine-tuning dataset (e.g., `droid_wipe`)
    run_root_dir: Path = Path("runs")                               # Path to directory to store logs & checkpoints
    adapter_tmp_dir: Path = Path("adapter-tmp")                     # Temporary directory for LoRA weights before fusing

    # Fine-tuning Parameters
    batch_size: int = 16                                            # Fine-tuning batch size
    max_steps: int = 200_000                                        # Max number of fine-tuning steps
    save_steps: int = 5000                                          # Interval for checkpoint saving
    learning_rate: float = 5e-4                                     # Fine-tuning learning rate
    grad_accumulation_steps: int = 1                                # Gradient accumulation steps
    image_aug: bool = True                                          # Whether to train with image augmentations
    shuffle_buffer_size: int = 100_000                              # Dataloader shuffle buffer size (can reduce if OOM)
    save_latest_checkpoint_only: bool = True                        # Whether to save only one checkpoint per run and
                                                                    #   continually overwrite the latest checkpoint
                                                                    #   (If False, saves all checkpoints)

    # LoRA Arguments
    use_lora: bool = True                                           # Whether to use LoRA fine-tuning
    lora_rank: int = 32                                             # Rank of LoRA weight matrix
    lora_dropout: float = 0.0                                       # Dropout applied to LoRA weights
    use_quantization: bool = False                                  # Whether to 4-bit quantize VLA for LoRA fine-tuning
    use_flash_attention: bool = True                                # Whether to use Flash Attention 2 for faster training
                                                                    #   => CAUTION: Reduces memory but hurts performance
    use_sandwich_finetuning: bool = False                           # Qwen-only: freeze most weights and train a
                                                                    #   "sandwich" slice (vision/connector +
                                                                    #   embeddings + lm_head + final decoder block)

    # Tracking Parameters
    wandb_project: str = "openvla"                                  # Name of W&B project to log to (use default!)
    wandb_entity: str = "stanford-voltron"                          # Name of entity to log under
    run_id_note: Optional[str] = None                               # Extra note for logging, Weights & Biases

    # fmt: on


@draccus.wrap()
def finetune(cfg: FinetuneConfig) -> None:
    validate_model_family(cfg.model_family, context="vla-scripts/finetune.py")
    if cfg.use_sandwich_finetuning:
        if cfg.model_family != QWEN25_VL_3B_OPENVLA_FAMILY:
            raise RuntimeError("`use_sandwich_finetuning=True` is currently only supported for qwen2.5-vl-3b-openvla.")
        if cfg.use_lora:
            print("[*] Sandwich fine-tuning enabled; overriding `use_lora=False` for this run")
            cfg.use_lora = False
        if cfg.use_quantization:
            raise RuntimeError("Sandwich fine-tuning does not support quantization in the current implementation.")
    print(f"Fine-tuning `{cfg.model_family}` model `{cfg.vla_path}` on `{cfg.dataset_name}`")

    # [Validate] Ensure GPU Available & Set Device / Distributed Context
    assert torch.cuda.is_available(), "Fine-tuning assumes at least one GPU is available!"
    distributed_state = PartialState()
    torch.cuda.set_device(device_id := distributed_state.local_process_index)
    torch.cuda.empty_cache()

    # Configure Unique Experiment ID & Log Directory
    exp_id = (
        f"{cfg.vla_path.split('/')[-1]}+{cfg.dataset_name}"
        f"+b{cfg.batch_size * cfg.grad_accumulation_steps}"
        f"+lr-{cfg.learning_rate}"
    )
    if cfg.use_lora:
        exp_id += f"+lora-r{cfg.lora_rank}+dropout-{cfg.lora_dropout}"
    if cfg.use_sandwich_finetuning:
        exp_id += "+sandwich"
    if cfg.use_quantization:
        exp_id += "+q-4bit"
    if cfg.run_id_note is not None:
        exp_id += f"--{cfg.run_id_note}"
    if cfg.image_aug:
        exp_id += "--image_aug"

    # Start =>> Build Directories
    run_dir, adapter_dir = cfg.run_root_dir / exp_id, cfg.adapter_tmp_dir / exp_id
    os.makedirs(run_dir, exist_ok=True)

    # Quantization Config =>> only if LoRA fine-tuning
    quantization_config = None
    if cfg.use_quantization:
        assert cfg.use_lora, "Quantized training only supported for LoRA fine-tuning!"
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
        )

    attn_implementation = "eager"
    if cfg.use_flash_attention:
        if importlib.util.find_spec("flash_attn") is not None:
            attn_implementation = "flash_attention_2"
        elif distributed_state.is_main_process:
            print("[*] flash_attn not found; falling back to eager attention for training")

    qwen_action_tokens = None
    # Register OpenVLA model to HF Auto Classes (not needed if the model is on HF Hub)
    if cfg.model_family == OPENVLA_FAMILY:
        from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq

        from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
        from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
        from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor

        AutoConfig.register("openvla", OpenVLAConfig)
        AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
        AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
        AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)
        processor = AutoProcessor.from_pretrained(cfg.vla_path, trust_remote_code=True)
        vla = AutoModelForVision2Seq.from_pretrained(
            cfg.vla_path,
            torch_dtype=torch.bfloat16,
            quantization_config=quantization_config,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            device_map={"": device_id} if cfg.use_quantization else None,
            attn_implementation=attn_implementation,
        )
    elif cfg.model_family == QWEN25_VL_3B_OPENVLA_FAMILY:
        validate_qwen25_runtime(context="vla-scripts/finetune.py")
        if cfg.use_quantization:
            raise RuntimeError(
                "The Qwen2.5-VL OpenVLA-style path currently requires `--use_quantization False`. "
                "This avoids mixing freshly-added action special tokens with 4-bit adapter initialization before the "
                "token path has been fully validated."
            )
        processor = AutoProcessor.from_pretrained(cfg.vla_path, trust_remote_code=True)
        qwen_action_tokens = ensure_action_special_tokens(processor.tokenizer)
        vla = AutoModelForImageTextToText.from_pretrained(
            cfg.vla_path,
            torch_dtype=torch.bfloat16,
            quantization_config=quantization_config,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            device_map={"": device_id} if cfg.use_quantization else None,
            attn_implementation=attn_implementation,
        )
        vla.resize_token_embeddings(len(processor.tokenizer))
    elif cfg.model_family == QWEN25_VL_3B_REGRESSION_FAMILY:
        validate_qwen25_runtime(context="vla-scripts/finetune.py")
        raise RuntimeError(
            "Qwen2.5-VL-3B regression mode now has data/model scaffolding in the repository, but this training script "
            "still follows the legacy OpenVLA token-prediction loop. The next incremental step is to add a native "
            "Qwen2.5-VL regression branch here without touching the existing OpenVLA path."
        )
    else:
        raise ValueError(f"Unexpected model_family: {cfg.model_family}")

    # Device Placement =>> note that BitsAndBytes automatically handles for quantized training
    if cfg.use_quantization:
        vla = prepare_model_for_kbit_training(vla)
        # Move any CPU-resident buffers (e.g., rotary embedding inv_freq) to GPU.
        # 4-bit quantized weights cannot use .to(), but plain buffers can.
        for buf in vla.buffers():
            if buf.device.type == "cpu":
                buf.data = buf.data.to(device_id)
    else:
        vla = vla.to(device_id)

    if cfg.model_family == QWEN25_VL_3B_OPENVLA_FAMILY and cfg.use_sandwich_finetuning:
        configure_qwen25_sandwich_trainability(vla, distributed_state)

    # [LoRA] Wrap Model w/ PEFT `LoraConfig` =>> by default we set `target_modules=all-linear`
    resume_step = 0
    if cfg.use_lora:
        step_file = adapter_dir / "training_step.txt"
        if adapter_dir.exists() and (adapter_dir / "adapter_config.json").exists():
            # Resume from existing checkpoint
            if distributed_state.is_main_process:
                print(f"[Resume] Found existing adapter at {adapter_dir}, loading...")
            vla = PeftModel.from_pretrained(
                vla, str(adapter_dir), is_trainable=True, torch_device=f"cuda:{device_id}"
            )
            if step_file.exists():
                resume_step = int(step_file.read_text().strip())
                if distributed_state.is_main_process:
                    print(f"[Resume] Resuming from step {resume_step}")
                    print(f"[Resume] Fast-forwarding through {resume_step * cfg.grad_accumulation_steps} previously seen batches.")
            elif distributed_state.is_main_process:
                print(f"[Resume] Adapter weights found at {adapter_dir}, but {step_file} is missing.")
                print("[Resume] Falling back to step 0. Create training_step.txt to continue from a known step.")
        else:
            lora_config = LoraConfig(
                r=cfg.lora_rank,
                lora_alpha=min(cfg.lora_rank, 16),
                lora_dropout=cfg.lora_dropout,
                target_modules="all-linear",
                init_lora_weights="gaussian",
            )
            vla = get_peft_model(vla, lora_config)
        vla.print_trainable_parameters()

    # Wrap VLA in PyTorch DDP Wrapper for Multi-GPU Training
    vla = DDP(vla, device_ids=[device_id], find_unused_parameters=True, gradient_as_bucket_view=True,
              broadcast_buffers=not cfg.use_quantization)
    if cfg.use_quantization:
        vla._set_static_graph()  # Required when gradient checkpointing + DDP are used together

    # Create Optimizer =>> note that we default to a simple constant learning rate!
    trainable_params = [param for param in vla.parameters() if param.requires_grad]
    optimizer = AdamW(trainable_params, lr=cfg.learning_rate)

    # Create Action Tokenizer
    if cfg.model_family == QWEN25_VL_3B_OPENVLA_FAMILY:
        action_tokenizer = ActionTokenizer(processor.tokenizer, action_token_strings=qwen_action_tokens)
    else:
        action_tokenizer = ActionTokenizer(processor.tokenizer)

    # Load Fine-tuning Dataset =>> note that we use an RLDS-formatted dataset following Open X-Embodiment by default.
    #   =>> If you want to use a non-RLDS dataset (e.g., a standard PyTorch Dataset) see the following commented block.
    #   =>> Note that our training code does not loop over epochs because the RLDS loader does this implicitly; if using
    #       your own Dataset, make sure to add the appropriate logic to the training loop!
    #
    # ---
    # from prismatic.vla.datasets import DummyDataset
    #
    # vla_dataset = DummyDataset(
    #     action_tokenizer,
    #     processor.tokenizer,
    #     image_transform=processor.image_processor.apply_transform,
    #     prompt_builder_fn=PurePromptBuilder if "v01" not in cfg.vla_path else VicunaV15ChatPromptBuilder,
    # )
    # ---
    if cfg.model_family == QWEN25_VL_3B_OPENVLA_FAMILY:
        batch_transform = Qwen25VLActionPredictionTransform(action_tokenizer)
        image_size = getattr(processor.image_processor, "size", {"height": 224, "width": 224})
        resize_resolution = (int(image_size.get("height", 224)), int(image_size.get("width", 224)))
    else:
        batch_transform = RLDSBatchTransform(
            action_tokenizer,
            processor.tokenizer,
            image_transform=processor.image_processor.apply_transform,
            prompt_builder_fn=PurePromptBuilder if "v01" not in cfg.vla_path else VicunaV15ChatPromptBuilder,
        )
        resize_resolution = tuple(vla.module.config.image_sizes)
    vla_dataset = RLDSDataset(
        cfg.data_root_dir,
        cfg.dataset_name,
        batch_transform,
        resize_resolution=resize_resolution,
        shuffle_buffer_size=cfg.shuffle_buffer_size,
        image_aug=cfg.image_aug,
    )

    # [Important] Save Dataset Statistics =>> used to de-normalize actions for inference!
    if distributed_state.is_main_process:
        save_dataset_statistics(vla_dataset.dataset_statistics, run_dir)

    # Create Collator and DataLoader
    if cfg.model_family == QWEN25_VL_3B_OPENVLA_FAMILY:
        collator = PaddedCollatorForQwenActionPrediction(processor=processor, padding_side="right")
    else:
        collator = PaddedCollatorForActionPrediction(
            processor.tokenizer.model_max_length, processor.tokenizer.pad_token_id, padding_side="right"
        )
    dataloader = DataLoader(
        vla_dataset,
        batch_size=cfg.batch_size,
        sampler=None,
        collate_fn=collator,
        num_workers=0,  # Important =>> Set to 0 if using RLDS; TFDS rolls its own parallelism!
    )

    # Initialize Logging =>> W&B
    if distributed_state.is_main_process:
        wandb.init(entity=cfg.wandb_entity, project=cfg.wandb_project, name=f"ft+{exp_id}")

    # Deque to store recent train metrics (used for computing smoothened metrics for gradient accumulation)
    recent_losses = deque(maxlen=cfg.grad_accumulation_steps)
    recent_action_accuracies = deque(maxlen=cfg.grad_accumulation_steps)
    recent_l1_losses = deque(maxlen=cfg.grad_accumulation_steps)

    # Train!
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
        vla.train()
        optimizer.zero_grad()
        for batch_idx, batch in enumerate(dataloader):
            # Skip batches already trained before interruption
            if batch_idx < batches_to_skip:
                if skip_progress is not None:
                    skip_progress.update(1)
                    if batch_idx + 1 == batches_to_skip:
                        skip_progress.close()
                        skip_progress = None
                        if distributed_state.is_main_process:
                            print(f"[Resume] Finished fast-forwarding {batches_to_skip} batches. Resuming optimization now.")
                continue
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if cfg.model_family == QWEN25_VL_3B_OPENVLA_FAMILY:
                    model_inputs = {}
                    for key, value in batch.items():
                        if key == "dataset_names":
                            continue
                        if torch.is_tensor(value):
                            model_inputs[key] = value.to(device_id)
                            if key == "pixel_values":
                                model_inputs[key] = model_inputs[key].to(torch.bfloat16)
                        else:
                            model_inputs[key] = value
                    output: CausalLMOutputWithPast = vla(**model_inputs)
                else:
                    output: CausalLMOutputWithPast = vla(
                        input_ids=batch["input_ids"].to(device_id),
                        attention_mask=batch["attention_mask"].to(device_id),
                        pixel_values=batch["pixel_values"].to(torch.bfloat16).to(device_id),
                        labels=batch["labels"],
                    )
                loss = output.loss

            # Normalize loss to account for gradient accumulation
            normalized_loss = loss / cfg.grad_accumulation_steps

            # Backward pass
            normalized_loss.backward()

            # Compute gradient step index
            gradient_step_idx = batch_idx // cfg.grad_accumulation_steps
            should_log_metrics = gradient_step_idx % 10 == 0

            # Compute logging metrics without building an autograd graph
            with torch.no_grad():
                if cfg.model_family == QWEN25_VL_3B_OPENVLA_FAMILY:
                    action_logits = output.logits[:, :-1]
                else:
                    action_logits = output.logits[:, vla.module.vision_backbone.featurizer.patch_embed.num_patches : -1]
                action_preds = action_logits.argmax(dim=2)
                action_gt = batch["labels"][:, 1:].to(action_preds.device)
                mask = torch.as_tensor(
                    action_tokenizer.action_token_mask(action_gt.cpu().numpy()),
                    device=action_preds.device,
                    dtype=torch.bool,
                )

                correct_preds = (action_preds == action_gt) & mask
                action_accuracy = (
                    correct_preds.sum().float() / mask.sum().float()
                    if mask.any()
                    else torch.tensor(0.0, device=action_preds.device)
                )

                action_l1_value = recent_l1_losses[-1] if recent_l1_losses else 0.0
                if should_log_metrics and mask.any():
                    continuous_actions_pred = torch.as_tensor(
                        action_tokenizer.decode_token_ids_to_actions(action_preds[mask].cpu().numpy())
                    )
                    continuous_actions_gt = torch.as_tensor(
                        action_tokenizer.decode_token_ids_to_actions(action_gt[mask].cpu().numpy())
                    )
                    action_l1_value = torch.nn.functional.l1_loss(
                        continuous_actions_pred, continuous_actions_gt
                    ).item()

            # Store recent train metrics
            recent_losses.append(loss.item())
            recent_action_accuracies.append(action_accuracy.item())
            recent_l1_losses.append(action_l1_value)


            # Compute smoothened train metrics
            #   =>> Equal to current step metrics when not using gradient accumulation
            #   =>> Otherwise, equal to the average of metrics observed over micro-batches used for gradient accumulation
            smoothened_loss = sum(recent_losses) / len(recent_losses)
            smoothened_action_accuracy = sum(recent_action_accuracies) / len(recent_action_accuracies)
            smoothened_l1_loss = sum(recent_l1_losses) / len(recent_l1_losses)

            # Push Metrics to W&B (every 10 gradient steps)
            if distributed_state.is_main_process and gradient_step_idx % 10 == 0:
                wandb.log(
                    {
                        "train_loss": smoothened_loss,
                        "action_accuracy": smoothened_action_accuracy,
                        "l1_loss": smoothened_l1_loss,
                    },
                    step=gradient_step_idx,
                )

            # Optimizer Step
            if (batch_idx + 1) % cfg.grad_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
                progress.update()

            # Save Model Checkpoint =>> by default, only keeps the latest checkpoint, continually overwriting it!
            if gradient_step_idx > 0 and gradient_step_idx % cfg.save_steps == 0:
                if distributed_state.is_main_process:
                    print(f"Saving Model Checkpoint for Step {gradient_step_idx}")

                    # If LoRA, we first save adapter weights, then merge into full model; otherwise, default save!
                    save_dir = adapter_dir if cfg.use_lora else run_dir

                    # Save Processor & Weights
                    processor.save_pretrained(run_dir)
                    if cfg.model_family == QWEN25_VL_3B_OPENVLA_FAMILY:
                        qwen25_config = {
                            "model_family": cfg.model_family,
                            "base_model_id": cfg.vla_path,
                            "action_tokens": qwen_action_tokens,
                            "use_sandwich_finetuning": cfg.use_sandwich_finetuning,
                        }
                        with open(run_dir / "qwen25_openvla_config.json", "w") as f:
                            json.dump(qwen25_config, f, indent=2)
                    vla.module.save_pretrained(save_dir)
                    if cfg.model_family == QWEN25_VL_3B_OPENVLA_FAMILY:
                        with open(save_dir / "qwen25_openvla_config.json", "w") as f:
                            json.dump(qwen25_config, f, indent=2)

                # Wait for processor and adapter weights to be saved by main process
                dist.barrier()
                # Merge LoRA weights into model backbone for faster inference
                #   =>> Merging is slow and consumes ~16GB RAM per checkpoint; skip during training.
                #   =>> Use merge_lora_weights.py after training to merge adapter into the full model.
                if cfg.use_lora and distributed_state.is_main_process:
                    print(f"Saved LoRA adapter checkpoint for Step {gradient_step_idx} at: {adapter_dir}")
                    print("  (Skipping in-training merge to avoid RAM OOM. Run merge_lora_weights.py post-hoc.)")
                    # Record current step for resume
                    (adapter_dir / "training_step.txt").write_text(str(gradient_step_idx))

                # Block on Main Process Checkpointing
                dist.barrier()

                # Release Python and CUDA allocator caches after checkpointing.
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


                    (adapter_dir / "training_step.txt").write_text(str(gradient_step_idx))

                # Block on Main Process Checkpointing
                dist.barrier()

            # Stop training when max_steps is reached
            if gradient_step_idx == cfg.max_steps:
                print(f"Max step {cfg.max_steps} reached! Stopping training...")
                break


if __name__ == "__main__":
    finetune()
