"""Independent HTP implementation compatible with SCOUT.

This module follows the algorithm in *Hierarchical Token Prepending* but does
not vendor code from the official repository. HTP owns the sentence-block
layout and hidden-state rewiring; SCOUT remains a separate token-selection and
readout operation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch

from ..chunking import load_spacy_pipeline
from ..input_construction import ScoutInput, SemanticChunkSpan

PST_TOKEN = "<PST>"
BPST_TOKEN = "<B-PST>"


def ensure_htp_tokens(tokenizer, model, seed: int = 0) -> tuple[int, int]:
    reserved = (
        getattr(model.config, "model_type", None) == "mistral"
        and tokenizer.convert_ids_to_tokens(10) == "[control_8]"
        and tokenizer.convert_ids_to_tokens(11) == "[control_9]"
    )
    if reserved:
        pst, bpst = 10, 11
    else:
        tokenizer.add_special_tokens({"additional_special_tokens": [PST_TOKEN, BPST_TOKEN]})
        pst = tokenizer.convert_tokens_to_ids(PST_TOKEN)
        bpst = tokenizer.convert_tokens_to_ids(BPST_TOKEN)
    embeddings = model.get_input_embeddings()
    required = max(pst, bpst) + 1
    if required > embeddings.num_embeddings:
        device = embeddings.weight.device
        devices = (
            [device.index if device.index is not None else torch.cuda.current_device()]
            if device.type == "cuda"
            else []
        )
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            if devices:
                torch.cuda.default_generators[devices[0]].manual_seed(seed)
            model.resize_token_embeddings(required, mean_resizing=True)
        embeddings = model.get_input_embeddings()
        # Historical LLaMA runs kept HF's resized rows, unlike Mistral's
        # manual reserved-row initialization. Do not overwrite these samples.
        if getattr(model.config, "model_type", None) in {"llama", "gemma", "gemma2"}:
            return pst, bpst
    with (
        torch.no_grad(),
        torch.autocast(device_type=embeddings.weight.device.type, enabled=False),
    ):
        weights = embeddings.weight
        pending = [
            i for i in (pst, bpst) if not reserved or weights[i].float().norm() <= 1e-6
        ]
        if not pending:
            return pst, bpst
        weights[pending] = 0
        regular = weights.float()
        regular = regular[regular.norm(dim=-1) > 1e-6]
        if not len(regular):
            raise ValueError("HTP requires non-zero vocabulary embeddings")
        mean = regular.mean(dim=0)
        centered = regular - mean
        generator = torch.Generator(device=weights.device).manual_seed(seed)
        noise = torch.randn(2, weights.shape[1], device=weights.device, generator=generator)
        if len(regular) <= 65536:
            cov = centered.T @ centered / max(len(regular) - 1, 1)
            cov += torch.eye(cov.shape[0], device=cov.device) * 1e-5
            factor, info = torch.linalg.cholesky_ex(cov)
            if int(info.item()) == 0:
                samples = mean + noise @ factor.T
            else:
                logging.getLogger(__name__).warning(
                    "HTP covariance is not positive definite; using diagonal"
                )
                samples = mean + noise * centered.std(dim=0).clamp_min(1e-6)
        else:
            samples = mean + noise * centered.std(dim=0).clamp_min(1e-6)
        for index, slot in enumerate((pst, bpst)):
            if slot in pending:
                weights[slot].copy_(samples[index].to(weights.dtype))
    return pst, bpst


def htp_text_piece(
    text, tokenizer, pst_token_id, sentences_per_block=1, model_name="en_core_web_sm"
):
    """Construct and tokenize the complete PST-interleaved string before truncation."""
    text = (text.strip() or " ")[:4_500_000]
    nlp = load_spacy_pipeline(model_name)
    sentences = [s.text.strip() for s in nlp(text).sents if s.text.strip()]
    sentences = sentences or [text.strip() or " "]
    pst = tokenizer.decode([pst_token_id])
    parts = []
    for start in range(0, len(sentences), sentences_per_block):
        block = " ".join(sentences[start : start + sentences_per_block])
        if not block.endswith((".", "!", "?", '"')):
            block += "."
        parts.append(f"{pst} {block}")
    return tokenizer.encode(" ".join(parts), add_special_tokens=False)


def htp_prefix(tokenizer, instruction: str, mode: str) -> list[int]:
    """Preserve the distinct historical literal and legacy query templates."""
    bos = tokenizer.bos_token_id
    prefix = [bos] if bos is not None else []
    if not instruction:
        return prefix
    rendered = f"{instruction} Text:"
    if mode == "literal":
        return tokenizer.encode(rendered, add_special_tokens=True)
    if mode != "legacy_append_text":
        raise ValueError("invalid HTP instruction prefix mode")
    return prefix + tokenizer.encode(f" {rendered} Text:", add_special_tokens=False)


@dataclass(frozen=True)
class HTPLayout:
    model_input: ScoutInput
    pst_positions: tuple[int, ...]
    bpst_positions: tuple[int, ...]
    block_end_positions: tuple[int, ...]
    text_piece_tokens: int = 0


def _selector_windows(blocks, budget):
    if budget < 1:
        raise ValueError("HTP selector budget must be positive")
    groups = []
    current = []
    used = 0

    def flush():
        nonlocal current, used
        if current:
            groups.append(current)
        current, used = [], 0

    for candidates, pst, bpst in blocks:
        if len(candidates) > budget:
            flush()
            groups.extend(
                [(candidates[start : start + budget], pst, bpst)]
                for start in range(0, len(candidates), budget)
            )
        else:
            if current and used + len(candidates) > budget:
                flush()
            current.append((candidates, pst, bpst))
            used += len(candidates)
    if current:
        groups.append(current)
    return groups


def build_htp_layout(
    sentence_blocks: list[list[int]],
    *,
    bos_token_id: int | None,
    pst_token_id: int,
    bpst_token_id: int,
    max_body_tokens: int,
    scout_chunk_size: int | None = None,
    compression_prompt_token_ids: list[int] | None = None,
    anchor_tokens: int = 1,
    leading_token_ids: list[int] | None = None,
    text_piece_token_ids: list[int] | None = None,
    eos_token_id: int | None = None,
) -> HTPLayout:
    """Limit the PST-interleaved text piece, then prepend B-PST and append prompts.

    ``max_body_tokens`` retains its public argument name, but HTP follows the
    paper parser's text-piece budget, which includes PST tokens.
    """
    if max_body_tokens < 1:
        raise ValueError("HTP text-piece budget must be positive")
    if text_piece_token_ids is None:
        text_piece_token_ids = [
            token for block in sentence_blocks for token in [pst_token_id, *block]
        ]
    piece = list(text_piece_token_ids[:max_body_tokens])
    block_count = piece.count(pst_token_id)
    if not block_count:
        raise ValueError("HTP text piece must contain a PST slot")
    ids: list[int] = []
    body_mask: list[bool] = []
    prompt_mask: list[bool] = []
    if leading_token_ids is not None:
        ids.extend(leading_token_ids)
        body_mask.extend([False] * len(leading_token_ids))
        prompt_mask.extend([False] * len(leading_token_ids))
    elif bos_token_id is not None:
        ids.append(bos_token_id)
        body_mask.append(False)
        prompt_mask.append(False)
    common_prefix_end = len(ids)
    bpst_positions = tuple(range(len(ids), len(ids) + block_count))
    ids.extend([bpst_token_id] * block_count)
    body_mask.extend([False] * block_count)
    prompt_mask.extend([False] * block_count)
    piece_start = len(ids)
    ids.extend(piece)
    body_mask.extend(token not in (pst_token_id, bpst_token_id) for token in piece)
    prompt_mask.extend([False] * len(piece))
    text_end = len(ids)
    pst_positions = [
        piece_start + i for i, token in enumerate(piece) if token == pst_token_id
    ]
    block_ends = [p - 1 for p in pst_positions[1:]] + [text_end - 1]
    if eos_token_id is not None:
        ids.append(eos_token_id)
        body_mask.append(False)
        prompt_mask.append(False)
    chunks: list[SemanticChunkSpan] = []
    prompt_ids = compression_prompt_token_ids or []
    blocks = []
    for index, pst in enumerate(pst_positions):
        stop = pst_positions[index + 1] if index + 1 < block_count else text_end
        candidates = [p for p in range(pst + 1, stop) if body_mask[p]]
        if candidates:
            blocks.append((candidates, pst, bpst_positions[index]))
    if not any(body_mask):
        raise ValueError("HTP text-piece budget left no real text tokens")

    if scout_chunk_size is not None:
        if not prompt_ids:
            raise ValueError("HTP+SCOUT requires a non-empty compression prompt")
        if not 1 <= anchor_tokens <= len(prompt_ids):
            raise ValueError("anchor_tokens must fit inside the compression prompt")
        for group in _selector_windows(blocks, scout_chunk_size):
            candidates = [p for positions, _, _ in group for p in positions]
            context = [p for positions, pst, bpst in group for p in [bpst, pst, *positions]]
            prompt_start = len(ids)
            ids.extend(prompt_ids)
            body_mask.extend([False] * len(prompt_ids))
            prompt_mask.extend([True] * len(prompt_ids))
            prompt_end = len(ids)
            chunks.append(
                SemanticChunkSpan(
                    body_start=candidates[0],
                    body_end=candidates[-1] + 1,
                    anchor_start=prompt_end - anchor_tokens,
                    anchor_end=prompt_end,
                    prompt_start=prompt_start,
                    candidate_positions=tuple(candidates),
                    context_positions=tuple(context),
                )
            )
    model_input = ScoutInput(
        input_ids=tuple(ids),
        body_mask=tuple(body_mask),
        compression_prompt_mask=tuple(prompt_mask),
        chunks=tuple(chunks),
        common_prefix_end=common_prefix_end,
    )
    return HTPLayout(
        model_input=model_input,
        pst_positions=tuple(pst_positions),
        bpst_positions=bpst_positions,
        block_end_positions=tuple(block_ends),
        text_piece_tokens=len(piece),
    )


class HTPRewirer:
    """Copy each block-end hidden state into PST and B-PST slots."""

    def __init__(self, model, start: int, end: int):
        from ..attention_scoring import decoder_backbone

        self.layers = decoder_backbone(model).layers
        if not 0 <= start < end <= len(self.layers):
            raise ValueError("invalid HTP rewiring range")
        self.start, self.end = start, end
        self.layout: HTPLayout | None = None
        self.handles: list = []

    def set_layout(self, layout: HTPLayout) -> None:
        self.layout = layout

    def _hook(self, _module, args, kwargs):
        if self.layout is None:
            return args, kwargs
        hidden = args[0] if args else kwargs["hidden_states"]
        hidden = hidden.clone()
        ends = torch.tensor(self.layout.block_end_positions, device=hidden.device)
        pst = torch.tensor(self.layout.pst_positions, device=hidden.device)
        bpst = torch.tensor(self.layout.bpst_positions, device=hidden.device)
        source = hidden[0, ends].clone()
        hidden[0, pst] = source
        hidden[0, bpst] = source
        if args:
            return (hidden, *args[1:]), kwargs
        kwargs["hidden_states"] = hidden
        return args, kwargs

    def install(self) -> None:
        for layer in self.layers[self.start : self.end]:
            self.handles.append(
                layer.register_forward_pre_hook(self._hook, with_kwargs=True)
            )

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.layout = None

    def __enter__(self):
        self.install()
        return self

    def __exit__(self, *_exc):
        self.remove()
