#!/usr/bin/env bash

# Train: Qwen2.5-VL-3B-Instruct with OpenVLA-style action-token prediction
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
  --run_root_dir ./runs \
  --adapter_tmp_dir ./adapter-tmp \
  --batch_size 8 \
  --grad_accumulation_steps 1 \
  --learning_rate 2e-4 \
  --max_steps 150000 \
  --save_steps 5000 \
  --use_lora True \
  --lora_rank 32 \
  --lora_dropout 0.0 \
  --use_quantization False \
  --use_flash_attention True \
  --image_aug True \
  --wandb_project openvla-qwen25 \
  --wandb_entity stanford-voltron \
  --run_id_note libero-goal-qwen25-openvla

# Merge LoRA adapter after training
cd /home/luchangxin/openvla/openvla-main && \
export PYTHONPATH=/home/luchangxin/openvla/openvla-main:${PYTHONPATH:-} && \
/home/luchangxin/miniconda3/envs/openvla-qwen25-clean/bin/python vla-scripts/merge_qwen25_openvla.py \
  --base_model_id Qwen/Qwen2.5-VL-3B-Instruct \
  --adapter_dir adapter-tmp/Qwen2.5-VL-3B-Instruct+libero_goal_no_noops+b8+lr-0.0002+lora-r32+dropout-0.0--libero-goal-qwen25-openvla--image_aug \
  --output_dir runs/qwen25-vl-3b-openvla-merged-libero-goal-no-noops--image_aug

# Evaluate in LIBERO
cd /home/luchangxin/openvla/openvla-main && \
export PYTHONPATH=/home/luchangxin/openvla/openvla-main:/home/luchangxin/openvla/openvla-main/LIBERO:${PYTHONPATH:-} && \
WANDB_MODE=disabled \
/home/luchangxin/miniconda3/envs/libero-eval/bin/python experiments/robot/libero/run_libero_eval.py \
  --model_family qwen2.5-vl-3b-openvla \
  --pretrained_checkpoint runs/qwen25-vl-3b-openvla-merged-libero-goal-no-noops--image_aug \
  --task_suite_name libero_goal \
  --center_crop True \
  --run_id_note qwen25-openvla-libero-goal \
  --use_wandb False
