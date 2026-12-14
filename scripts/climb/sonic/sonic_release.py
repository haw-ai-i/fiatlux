"""Where GEAR-SONIC's released policy files are: ``$SONIC_RELEASE_DIR/<name>`` (default
``~/tools/sonic_models/policy/release``) if the file is there, else downloaded once from NVIDIA's ``nvidia/GEAR-SONIC``
Hugging Face repo (its root ``model_encoder.onnx`` / ``model_decoder.onnx`` are byte-identical to the release folder's).
"""

import os

RELEASE_REPO = "nvidia/GEAR-SONIC"


def release_file(name: str) -> str:
    """Local path of the released ``name`` (e.g. ``model_decoder.onnx``), downloading it if no local copy exists."""
    local = os.path.join(
        os.path.expanduser(os.environ.get("SONIC_RELEASE_DIR", "~/tools/sonic_models/policy/release")), name
    )
    if os.path.isfile(local):
        return local
    from huggingface_hub import hf_hub_download

    return hf_hub_download(RELEASE_REPO, name)
