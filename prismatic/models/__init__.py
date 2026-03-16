"""Lazy exports for prismatic.models to avoid eager heavyweight imports."""


def available_model_names(*args, **kwargs):
    from .load import available_model_names as _available_model_names

    return _available_model_names(*args, **kwargs)


def available_models(*args, **kwargs):
    from .load import available_models as _available_models

    return _available_models(*args, **kwargs)


def get_model_description(*args, **kwargs):
    from .load import get_model_description as _get_model_description

    return _get_model_description(*args, **kwargs)


def load(*args, **kwargs):
    from .load import load as _load

    return _load(*args, **kwargs)


def load_vla(*args, **kwargs):
    from .load import load_vla as _load_vla

    return _load_vla(*args, **kwargs)


def get_llm_backbone_and_tokenizer(*args, **kwargs):
    from .materialize import get_llm_backbone_and_tokenizer as _get_llm_backbone_and_tokenizer

    return _get_llm_backbone_and_tokenizer(*args, **kwargs)


def get_vision_backbone_and_transform(*args, **kwargs):
    from .materialize import get_vision_backbone_and_transform as _get_vision_backbone_and_transform

    return _get_vision_backbone_and_transform(*args, **kwargs)


def get_vlm(*args, **kwargs):
    from .materialize import get_vlm as _get_vlm

    return _get_vlm(*args, **kwargs)
