#!/usr/bin/env bash

# Qwen2.5-VL-3B-Instruct regression backend commands
# Usage:
#   bash vla-scripts/qwen25_regression_commands.sh

# 1) Create an isolated environment for Qwen2.5-VL.
# python3 -m venv .venv-qwen25
# source .venv-qwen25/bin/activate
# pip install --upgrade pip
# pip install -r requirements-qwen25vl.txt

# 2) Fine-tune on an RLDS dataset.
cd /home/luchangxin/openvla/openvla-main && \
export CUDA_HOME=/usr/local/cuda && \
export CUDA_PATH=/usr/local/cuda && \
export PATH=/usr/local/cuda/bin:$PATH && \
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-} && \
WANDB_MODE=disabled \
CUDA_VISIBLE_DEVICES=0,1,2 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/luchangxin/miniconda3/envs/openvla-qwen25/bin/torchrun \
  --standalone \
  --nnodes 1 \
  --nproc-per-node 3 \
  vla-scripts/finetune_qwen25_regression.py \
  --base_model_id Qwen/Qwen2.5-VL-3B-Instruct \
  --data_root_dir /data3/lcx_data/libero \
  --dataset_name libero_goal_no_noops \
  --run_root_dir ./runs \
  --adapter_tmp_dir ./adapter-tmp \
  --use_lora True \
  --lora_rank 32 \
  --batch_size 8 \
  --grad_accumulation_steps 1 \
  --learning_rate 5e-4 \
  --image_aug True \
  --max_steps 150000 \
  --save_steps 5000 \
  --use_quantization True \
  --use_flash_attention True \
  --regression_loss huber \
  --image_resize_size 224 \
  --run_id_note libero-goal-qwen25


# 3) Merge LoRA adapter into a standalone model directory.
python vla-scripts/merge_qwen25_regression.py \
  --base_model_id Qwen/Qwen2.5-VL-3B-Instruct \
  --adapter_dir adapter-tmp/qwen25-vl-3b-regression+bridge_orig+b16+lr-0.0002+lora-r32+dropout-0.0--bridge-regression \
  --output_dir runs/qwen25-vl-3b-regression-merged-bridge

# 4) Evaluate on LIBERO.
python experiments/robot/libero/run_libero_eval.py \
  --model_family qwen2.5-vl-3b-regression \
  --pretrained_checkpoint runs/qwen25-vl-3b-regression-merged-bridge \
  --task_suite_name libero_goal \
  --center_crop False \
  --run_id_note qwen25-bridge \
  --use_wandb False

# 5) Evaluate on Bridge V2 / WidowX.
python experiments/robot/bridge/run_bridgev2_eval.py \
  --model_family qwen2.5-vl-3b-regression \
  --pretrained_checkpoint runs/qwen25-vl-3b-regression-merged-bridge \
  --center_crop False \
  --host_ip localhost \
  --port 5556 \
  --max_episodes 50 \
  --max_steps 60 \
  --control_frequency 5

# 6) Serve the merged policy over REST.
python vla-scripts/deploy_qwen25_regression.py \
  --checkpoint_path runs/qwen25-vl-3b-regression-merged-bridge \
  --host 0.0.0.0 \
  --port 8000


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
  --learning_rate 5e-4 \
  --max_steps 50000 \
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
