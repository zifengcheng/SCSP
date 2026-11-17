"""Version-scoped SDPA compatibility without changing attention semantics."""

from contextlib import contextmanager

import torch


@contextmanager
def expanded_sdpa_kv(device: torch.device):
    """Let pre-Ampere GPUs use efficient SDPA by explicitly expanding GQA KV."""
    if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] >= 8:
        yield
        return
    from transformers.integrations import sdpa_attention

    original = getattr(sdpa_attention, "use_gqa_in_sdpa", None)
    if original is None:
        yield
        return
    sdpa_attention.use_gqa_in_sdpa = lambda attention_mask, key: False
    try:
        yield
    finally:
        sdpa_attention.use_gqa_in_sdpa = original
