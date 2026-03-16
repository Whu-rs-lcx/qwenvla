"""Merge a LoRA-finetuned Qwen2.5-VL OpenVLA-style policy into a standalone model directory."""

import argparse
import json
import shutil
import sys
from pathlib import Path

from peft import PeftModel

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from prismatic.util import validate_qwen25_runtime
from prismatic.vla.action_tokenizer import ensure_action_special_tokens


def main() -> None:
    validate_qwen25_runtime(context="vla-scripts/merge_qwen25_openvla.py")
    from transformers import AutoModelForImageTextToText, AutoProcessor

    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model_id", type=str, default=None, help="Base Qwen2.5-VL model id or local path")
    parser.add_argument("--adapter_dir", type=str, required=True, help="LoRA adapter directory")
    parser.add_argument("--output_dir", type=str, required=True, help="Merged output directory")
    args = parser.parse_args()

    adapter_dir = Path(args.adapter_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(adapter_dir / "qwen25_openvla_config.json", "r") as f:
        meta = json.load(f)

    base_model_id = args.base_model_id or meta["base_model_id"]
    processor = AutoProcessor.from_pretrained(base_model_id, trust_remote_code=True)
    ensure_action_special_tokens(processor.tokenizer, n_bins=len(meta["action_tokens"]))
    base_model = AutoModelForImageTextToText.from_pretrained(
        base_model_id,
        torch_dtype="auto",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        device_map="cpu",
    )
    base_model.resize_token_embeddings(len(processor.tokenizer))

    model_with_adapter = PeftModel.from_pretrained(base_model, adapter_dir, is_trainable=False)
    merged_model = model_with_adapter.merge_and_unload()
    merged_model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)

    shutil.copy2(adapter_dir / "qwen25_openvla_config.json", output_dir / "qwen25_openvla_config.json")
    if (adapter_dir / "dataset_statistics.json").exists():
        shutil.copy2(adapter_dir / "dataset_statistics.json", output_dir / "dataset_statistics.json")

    print(f"Merged Qwen2.5-VL OpenVLA-style model saved to: {output_dir}")


if __name__ == "__main__":
    main()
