"""Command-line evaluation entry point."""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch

from . import __version__
from .config import ExperimentConfig
from .data import load_jsonl_retrieval, load_longembed
from .evaluation import evaluate_ndcg
from .modeling import LongContextEmbeddingEncoder
from .presets import paper_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", help="YAML experiment configuration")
    source.add_argument("--preset", help="Paper preset, e.g. mistral/8192/echo_scsp")
    parser.add_argument(
        "--model-path", help="Use a local model directory without changing the protocol"
    )
    parser.add_argument("--output-dir", help="Override result directory")
    parser.add_argument("--datasets", nargs="+", help="Override the preset dataset list")
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="Print resolved settings without loading a model",
    )
    parser.add_argument("--device", default=None, help="Optional Torch device override")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly replace existing dataset results",
    )
    parser.add_argument(
        "--local-dataset",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Add a BEIR-style queries/corpus/qrels JSONL directory",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = (
        paper_config(args.preset)
        if args.preset
        else ExperimentConfig.from_yaml(args.config)
    )
    if args.model_path:
        config = replace(config, model=replace(config.model, name_or_path=args.model_path))
    evaluation = config.evaluation
    if args.datasets:
        evaluation = replace(evaluation, datasets=tuple(args.datasets))
    if args.output_dir:
        evaluation = replace(evaluation, output_dir=args.output_dir)
    config = replace(config, evaluation=evaluation)
    if args.print_config:
        print(json.dumps(config.to_dict(), indent=2))
        return
    local = dict(item.split("=", 1) for item in args.local_dataset)
    output = Path(config.evaluation.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if not args.overwrite and any(
        (output / f"{name}.json").exists() for name in config.evaluation.datasets
    ):
        raise FileExistsError(
            "results already exist; choose a new --output-dir or pass --overwrite"
        )
    environment = {"torch": torch.__version__, "scsp": __version__}
    for package in (
        "transformers",
        "spacy",
        "en-core-web-sm",
        "datasets",
        "pytrec-eval-terrier",
    ):
        try:
            environment[package] = version(package)
        except PackageNotFoundError:
            environment[package] = None
    rows = []
    encoder = LongContextEmbeddingEncoder(config, device=args.device)
    try:
        if args.preset:
            expected_type = "mistral" if args.preset.startswith("mistral/") else "llama"
            architecture = encoder.model.config
            expected = {
                "model_type": expected_type,
                "num_hidden_layers": 32,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "hidden_size": 4096,
            }
            if any(
                getattr(architecture, key, None) != value for key, value in expected.items()
            ):
                raise ValueError(
                    "checkpoint architecture does not match the selected paper preset"
                )
        for name in config.evaluation.datasets:
            dataset = (
                load_jsonl_retrieval(local[name]) if name in local else load_longembed(name)
            )
            query_ids = list(dataset.queries)
            document_ids = list(dataset.corpus)
            print(
                f"[{name}] Encoding {len(query_ids)} queries and {len(document_ids)} documents",
                flush=True,
            )
            if encoder.device.type == "cuda":
                torch.cuda.synchronize(encoder.device)
                torch.cuda.reset_peak_memory_stats(encoder.device)
            start = time.perf_counter()
            query_embeddings = encoder.encode(
                dataset.queries.values(),
                is_query=True,
                instruction=config.evaluation.query_instruction,
            )
            encoder.reset_stats()
            document_embeddings = encoder.encode(dataset.corpus.values(), is_query=False)
            if encoder.device.type == "cuda":
                torch.cuda.synchronize(encoder.device)
            metrics = evaluate_ndcg(
                query_embeddings,
                document_embeddings,
                query_ids,
                document_ids,
                dataset.qrels,
            )
            row = {
                "dataset": name,
                "method": config.method,
                **metrics,
                **encoder.stats.as_dict(),
                "wall_seconds": time.perf_counter() - start,
                "peak_mem_mib": torch.cuda.max_memory_allocated(encoder.device) / 1024**2
                if encoder.device.type == "cuda"
                else 0,
            }
            rows.append(row)
            (output / f"{name}.json").write_text(
                json.dumps(
                    {
                        "protocol_version": "paper-tables-v2",
                        "preset": args.preset,
                        "config": config.to_dict(),
                        "metrics": row,
                        "environment": environment,
                        "htp_slot_ids": encoder._htp_tokens,
                        "resolved_model_config": encoder.model.config.to_dict(),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            print(
                f"[{name}] nDCG@10={100 * metrics['ndcg@10']:.4f} wall={row['wall_seconds']:.1f}s",
                flush=True,
            )
    finally:
        encoder.close()


if __name__ == "__main__":
    main()
