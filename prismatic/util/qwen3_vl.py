"""
qwen3_vl.py

Guardrails for the experimental Qwen3-VL-2B backend integration.

The current OpenVLA/Prismatic stack assumes a split architecture:
    - standalone vision backbone
    - standalone causal LLM backbone
    - Prismatic projector that stitches both together

Native Qwen3-VL models are monolithic multimodal models with their own
vision tower and multimodal connector. That makes them incompatible with
the existing training path unless we add a parallel native backend.
"""

from importlib.metadata import PackageNotFoundError, version
from typing import Final


QWEN3_VL_2B_FAMILY: Final[str] = "qwen3-vl-2b"
OPENVLA_FAMILY: Final[str] = "openvla"
SUPPORTED_MODEL_FAMILIES: Final[tuple[str, ...]] = (OPENVLA_FAMILY, QWEN3_VL_2B_FAMILY)
MIN_TRANSFORMERS_VERSION_FOR_QWEN3_VL: Final[str] = "4.57.0"


def _parse_semver(raw: str) -> tuple[int, int, int]:
    parts = raw.split(".")
    major = int(parts[0]) if len(parts) > 0 and parts[0].isdigit() else 0
    minor = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
    patch_digits = []
    if len(parts) > 2:
        for ch in parts[2]:
            if ch.isdigit():
                patch_digits.append(ch)
            else:
                break
    patch = int("".join(patch_digits)) if patch_digits else 0
    return major, minor, patch


def _get_transformers_version() -> str:
    try:
        return version("transformers")
    except PackageNotFoundError:
        return "not-installed"


def validate_model_family(model_family: str, context: str) -> None:
    if model_family not in SUPPORTED_MODEL_FAMILIES:
        raise ValueError(
            f"Unsupported model_family `{model_family}` in {context}. "
            f"Choose from: {SUPPORTED_MODEL_FAMILIES}"
        )

    if model_family == OPENVLA_FAMILY:
        return

    transformers_version = _get_transformers_version()
    version_ok = transformers_version != "not-installed" and _parse_semver(transformers_version) >= _parse_semver(
        MIN_TRANSFORMERS_VERSION_FOR_QWEN3_VL
    )

    raise RuntimeError(
        f"`model_family={QWEN3_VL_2B_FAMILY}` is wired in as an experimental selection in {context}, "
        "but the native backend is not implemented yet.\n"
        f"- Detected transformers version: {transformers_version}\n"
        f"- Minimum version for native Qwen3-VL loading: {MIN_TRANSFORMERS_VERSION_FOR_QWEN3_VL}\n"
        "- Current blocker 1: this repository pins a split Prismatic/OpenVLA architecture "
        "(vision backbone + causal LLM + projector), while Qwen3-VL is a monolithic multimodal model.\n"
        "- Current blocker 2: the existing VLA training/eval code assumes OpenVLA-specific interfaces such as "
        "`predict_action`, `config.image_sizes`, and OpenVLA processor/image transforms.\n"
        "- Recommended engineering path: add a parallel native Qwen3-VL backend instead of mutating the current "
        "OpenVLA training path.\n"
        + (
            ""
            if version_ok
            else "- Immediate prerequisite: upgrade the Qwen3-VL environment to a newer transformers release in an "
            "isolated env or optional extra, so existing OpenVLA jobs remain reproducible.\n"
        )
    )
