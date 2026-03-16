#!/usr/bin/env bash

# Train: Qwen2.5-VL-3B-Instruct with OpenVLA-style action-token prediction
# and sandwich fine-tuning (no LoRA, no merge step required).
cd /home/luchangxin/openvla/openvla-main && \
export PYTHONPATH=/home/luchangxin/openvla/openvla-main:${PYTHONPATH:-} && \
export CUDA_HOME=/usr/local/cuda && \
export CUDA_PATH=/usr/local/cuda && \
export PATH=/usr/local/cuda/bin:$PATH && \
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-} && \
WANDB_MODE=disabled \
CUDA_VISIBLE_DEVICES=0,1,2 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/luchangxin/miniconda3/envs/openvla-qwen25-clean/bin/torchrun \
  --standalone \
  --nnodes 1 \
  --nproc-per-node 3 \
  vla-scripts/finetune.py \
  --model_family qwen2.5-vl-3b-openvla \
  --vla_path Qwen/Qwen2.5-VL-3B-Instruct \
  --data_root_dir /data3/lcx_data/libero \
  --dataset_name libero_goal_no_noops \
  --run_root_dir ./runs/qwen \
  --adapter_tmp_dir ./adapter-tmp/qwen \
  --batch_size 8 \
  --grad_accumulation_steps 1 \
  --learning_rate 2e-4 \
  --max_steps 50000 \
  --save_steps 5000 \
  --use_lora False \
  --use_sandwich_finetuning True \
  --use_quantization False \
  --use_flash_attention False \
  --image_aug True \
  --wandb_project openvla-qwen25 \
  --wandb_entity stanford-voltron \
  --run_id_note libero-goal-qwen25-openvla-sandwich

# Evaluate directly from the saved run directory (no LoRA merge needed).
cd /home/luchangxin/openvla/openvla-main && \
export PYTHONPATH=/home/luchangxin/openvla/openvla-main:/home/luchangxin/openvla/openvla-main/LIBERO:${PYTHONPATH:-} && \
WANDB_MODE=disabled \
/home/luchangxin/miniconda3/envs/libero-eval/bin/python experiments/robot/libero/run_libero_eval.py \
  --model_family qwen2.5-vl-3b-openvla \
  --pretrained_checkpoint runs/qwen/Qwen2.5-VL-3B-Instruct+libero_goal_no_noops+b8+lr-0.0002+sandwich--libero-goal-qwen25-openvla-sandwich--image_aug \
  --task_suite_name libero_goal \
  --center_crop True \
  --run_id_note qwen25-openvla-sandwich-libero-goal \
  --use_wandb False
