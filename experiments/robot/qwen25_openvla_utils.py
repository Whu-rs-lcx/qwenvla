"""Utilities for evaluating Qwen2.5-VL with the OpenVLA action-token objective."""

import importlib.util
import json
import os
import time

import numpy as np
import tensorflow as tf
import torch
from PIL import Image

from prismatic.models.vlas import Qwen25VLOpenVLA
from prismatic.util import validate_qwen25_runtime
from prismatic.vla.action_tokenizer import ActionTokenizer

ACTION_DIM = 7
DATE = time.strftime("%Y_%m_%d")
DATE_TIME = time.strftime("%Y_%m_%d-%H_%M_%S")
DEVICE = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
np.set_printoptions(formatter={"float": lambda x: "{0:0.3f}".format(x)})


def get_qwen25_openvla(cfg):
    validate_qwen25_runtime(context="experiments/robot/qwen25_openvla_utils.py")
    from transformers import AutoModelForImageTextToText, AutoProcessor

    print("[*] Instantiating Qwen2.5-VL OpenVLA-style policy")
    attn_implementation = "flash_attention_2" if importlib.util.find_spec("flash_attn") is not None else "eager"
    if attn_implementation == "eager":
        print("[*] flash_attn not found; falling back to eager attention for evaluation")

    processor = AutoProcessor.from_pretrained(cfg.pretrained_checkpoint, trust_remote_code=True)
    base_model = AutoModelForImageTextToText.from_pretrained(
        cfg.pretrained_checkpoint,
        attn_implementation=attn_implementation,
        torch_dtype=torch.bfloat16,
        load_in_8bit=cfg.load_in_8bit,
        load_in_4bit=cfg.load_in_4bit,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    if not cfg.load_in_8bit and not cfg.load_in_4bit:
        base_model = base_model.to(DEVICE)

    with open(os.path.join(cfg.pretrained_checkpoint, "qwen25_openvla_config.json"), "r") as f:
        meta = json.load(f)

    action_tokenizer = ActionTokenizer(processor.tokenizer, action_token_strings=meta["action_tokens"])
    policy = Qwen25VLOpenVLA(model=base_model, processor=processor, action_tokenizer=action_tokenizer)
    dataset_statistics_path = os.path.join(cfg.pretrained_checkpoint, "dataset_statistics.json")
    if os.path.isfile(dataset_statistics_path):
        with open(dataset_statistics_path, "r") as f:
            policy.norm_stats = json.load(f)

    policy = policy.to(DEVICE)
    policy.eval()
    return policy


def crop_and_resize(image, crop_scale, batch_size):
    assert image.shape.ndims == 3 or image.shape.ndims == 4
    expanded_dims = False
    if image.shape.ndims == 3:
        image = tf.expand_dims(image, axis=0)
        expanded_dims = True

    new_heights = tf.reshape(tf.clip_by_value(tf.sqrt(crop_scale), 0, 1), shape=(batch_size,))
    new_widths = tf.reshape(tf.clip_by_value(tf.sqrt(crop_scale), 0, 1), shape=(batch_size,))
    height_offsets = (1 - new_heights) / 2
    width_offsets = (1 - new_widths) / 2
    bounding_boxes = tf.stack(
        [height_offsets, width_offsets, height_offsets + new_heights, width_offsets + new_widths],
        axis=1,
    )
    image = tf.image.crop_and_resize(image, bounding_boxes, tf.range(batch_size), (224, 224))
    if expanded_dims:
        image = image[0]
    return image


def get_qwen25_openvla_action(policy, obs, task_label, unnorm_key, center_crop=False):
    image = Image.fromarray(obs["full_image"]).convert("RGB")
    if center_crop:
        batch_size = 1
        crop_scale = 0.9
        image_tf = tf.convert_to_tensor(np.array(image))
        orig_dtype = image_tf.dtype
        image_tf = tf.image.convert_image_dtype(image_tf, tf.float32)
        image_tf = crop_and_resize(image_tf, crop_scale, batch_size)
        image_tf = tf.clip_by_value(image_tf, 0, 1)
        image_tf = tf.image.convert_image_dtype(image_tf, orig_dtype, saturate=True)
        image = Image.fromarray(image_tf.numpy()).convert("RGB")

    action = policy.predict_action(image=image, instruction=task_label, unnorm_key=unnorm_key)
    assert action.shape == (ACTION_DIM,)
    return action
