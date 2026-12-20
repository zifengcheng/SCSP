"""Audited, row-wise settings for the two main comparison tables."""

from .config import EvaluationConfig, ExperimentConfig, HTPConfig, ModelConfig, ScoutConfig

PAPER_DATASETS = (
    "QMSum",
    "2WikiMultihopQA",
    "SummScreenFD",
    "NarrativeQA",
    "LongBench-MultiFieldQA-all150-dedup",
)
MISTRAL_REVISION = "c170c708c41dac9275d15a8fff4eca08d52bab71"
RATIOS = {
    ("mistral", 512): (1.25, 1.0, 1.25),
    ("mistral", 8192): (1.75, 1.5, 2.5),
    ("llama", 512): (1.75, 1.5, 2.0),
    ("llama", 8192): (2.5, 2.5, 2.25),
}


def paper_config(name: str) -> ExperimentConfig:
    """Resolve MODEL/LENGTH/METHOD; legacy scout spellings remain supported."""
    parts = name.split("/")
    if len(parts) != 3:
        raise ValueError("preset must be MODEL/LENGTH/METHOD, e.g. mistral/8192/scsp")
    model, length_text, method = parts
    length = int(length_text)
    if (model, length) not in RATIOS:
        raise ValueError("paper presets support mistral/llama and lengths 512/8192")
    method = {"scsp": "scout", "echo_scsp": "echo_scout", "htp_scsp": "htp_scout"}.get(
        method, method
    )
    parent = {
        "vanilla": 0,
        "scout": 0,
        "echo": 1,
        "echo_scout": 1,
        "htp": 2,
        "htp_scout": 2,
    }
    if method not in parent:
        raise ValueError("unknown paper method")
    family = parent[method]
    if model == "mistral":
        readout = -1 if family == 1 else -3
        checkpoint = "mistralai/Mistral-7B-Instruct-v0.3"
    else:
        checkpoint = "meta-llama/Llama-3.1-8B-Instruct"
        readout = -6 if family == 0 else -3
        if family == 2 and (length == 512 or method == "htp_scout"):
            readout = -2
    query_batch = (
        8
        if model == "llama" and family == 1 and (length == 512 or method == "echo_scout")
        else 16
    )
    return ExperimentConfig(
        method=method,
        model=ModelConfig(
            name_or_path=checkpoint,
            revision=MISTRAL_REVISION if model == "mistral" else None,
            max_body_tokens=length,
            readout_layer=readout,
            dtype="float16",
        ),
        scout=ScoutConfig(
            chunk_size=256 if length == 512 else 512,
            selection_ratio=RATIOS[(model, length)][family],
        ),
        htp=HTPConfig(
            instruction_prefix_mode="literal" if model == "llama" else "legacy_append_text"
        ),
        evaluation=EvaluationConfig(
            datasets=PAPER_DATASETS,
            query_batch_size=query_batch,
            output_dir=f"results/paper/{model}/{length}/{method}",
        ),
    )
