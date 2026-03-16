"""
Lightweight top-level exports for the prismatic package.

Keep imports lazy so codepaths that only need small utility submodules
do not immediately trigger the full model/backbone dependency graph.
"""


def available_model_names():
    from .models import available_model_names as _available_model_names

    return _available_model_names()


def available_models():
    from .models import available_models as _available_models

    return _available_models()


def get_model_description(model_id_or_name):
    from .models import get_model_description as _get_model_description

    return _get_model_description(model_id_or_name)


def load(*args, **kwargs):
    from .models import load as _load

    return _load(*args, **kwargs)
