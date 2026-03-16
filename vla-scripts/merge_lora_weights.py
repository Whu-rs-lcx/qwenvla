"""
训练完成后，将 LoRA adapter 合并进基础模型，生成可直接用于推理的完整模型。

用法:
    python vla-scripts/merge_lora_weights.py \
        --vla_path /data1/lcx/dataset/openvla-7b \
        --adapter_dir runs/<run_name>/adapter_tmp \
        --output_dir runs/<run_name>
"""

import argparse
from pathlib import Path
from transformers import AutoModelForVision2Seq, AutoProcessor
from peft import PeftModel

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vla_path", type=str, required=True, help="原始基础模型路径")
    parser.add_argument("--adapter_dir", type=str, required=True, help="LoRA adapter 保存目录")
    parser.add_argument("--output_dir", type=str, required=True, help="合并后模型的输出目录")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading base model from: {args.vla_path}")
    base_vla = AutoModelForVision2Seq.from_pretrained(
        args.vla_path,
        torch_dtype="auto",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        device_map="cpu",
    )

    print(f"Loading LoRA adapter from: {args.adapter_dir}")
    merged_vla = PeftModel.from_pretrained(base_vla, args.adapter_dir, is_trainable=False)

    print("Merging LoRA weights into base model...")
    merged_vla = merged_vla.merge_and_unload()

    print(f"Saving merged model to: {output_dir}")
    merged_vla.save_pretrained(output_dir)

    print("Saving processor...")
    processor = AutoProcessor.from_pretrained(args.vla_path, trust_remote_code=True)
    processor.save_pretrained(output_dir)

    print("Done! Merged model saved at:", output_dir)

if __name__ == "__main__":
    main()
