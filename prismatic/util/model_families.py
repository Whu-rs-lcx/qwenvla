"""
model_families.py

Central registry for high-level model-family selections used by training,
evaluation, and deployment entrypoints.
"""

from importlib.metadata import PackageNotFoundError, version
from typing import Final


OPENVLA_FAMILY: Final[str] = "openvla"
QWEN25_VL_3B_OPENVLA_FAMILY: Final[str] = "qwen2.5-vl-3b-openvla"
QWEN25_VL_3B_REGRESSION_FAMILY: Final[str] = "qwen2.5-vl-3b-regression"

SUPPORTED_MODEL_FAMILIES: Final[tuple[str, ...]] = (
    OPENVLA_FAMILY,
    QWEN25_VL_3B_OPENVLA_FAMILY,
    QWEN25_VL_3B_REGRESSION_FAMILY,
)

MIN_TRANSFORMERS_VERSION_FOR_QWEN25_VL: Final[str] = "4.49.0"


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


def get_transformers_version() -> str:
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


def validate_qwen25_runtime(context: str) -> None:
    transformers_version = get_transformers_version()
    version_ok = transformers_version != "not-installed" and _parse_semver(transformers_version) >= _parse_semver(
        MIN_TRANSFORMERS_VERSION_FOR_QWEN25_VL
    )
    if version_ok:
        return

    raise RuntimeError(
        f"Qwen2.5-VL runtime requested in {context}, but the current environment is incompatible.\n"
        f"- Detected transformers version: {transformers_version}\n"
        f"- Minimum version required for Qwen2.5-VL: {MIN_TRANSFORMERS_VERSION_FOR_QWEN25_VL}\n"
        "- Keep the legacy OpenVLA environment pinned for reproducibility, and use an isolated environment or optional "
        "dependency set for the Qwen2.5-VL backend."
    )
