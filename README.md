# SCSP

Training-free selective pooling for long-context document embeddings. SCSP
uses sentence-aware chunks and isolated compression prompts to select real
text tokens, then mean-pools their representations into one document vector.
It composes with Vanilla Mean, Echo and HTP without training a new model.

## Install

Install a PyTorch build compatible with your accelerator, then:

```bash
pip install -e '.[dev]'
python -m spacy download en_core_web_sm
```

The tested protocol uses Transformers 4.55.2 and spaCy's `en_core_web_sm` 3.8.0.
Model weights are not bundled. Obtain access to gated checkpoints separately.
No chat template is applied.

## Reproduce the Main Tables

**Use the audited presets, rather than manually adapting a single YAML to
every model and method.** Each preset includes the readout, ratio, query
template, chunk budget, HTP settings, and all five datasets.

```bash
# Inspect settings without loading weights or downloading datasets.
scsp-eval --preset mistral/512/echo --print-config

# Start with the previously discrepant Echo example.
scsp-eval --preset mistral/512/echo --datasets SummScreenFD

# Main SCSP configuration on all five datasets.
scsp-eval --preset mistral/8192/scsp

# LLaMA composition, optionally using an existing model directory.
scsp-eval --preset llama/8192/htp_scsp --model-path /path/to/model
```

Preset syntax is `MODEL/LENGTH/METHOD`:

| Field | Values |
|---|---|
| Model | `mistral`, `llama` |
| Body/text-piece limit | `512`, `8192` |
| Method | `vanilla`, `scsp`, `echo`, `echo_scsp`, `htp`, `htp_scsp` |

To run one complete six-method comparison, loading each model/method once
and evaluating all datasets in that process:

```bash
MODEL=mistral CONTEXT_LENGTH=8192 bash scripts/run_paper_tables.sh
```

Results include resolved configuration, environment versions, sequence
statistics, nDCG@1/10, elapsed seconds and peak allocated GPU memory. nDCG is
stored in `[0,1]`; multiply by 100 for the paper's percentage scale. Existing
results are protected: choose `--output-dir` or explicitly pass `--overwrite`.

### Configuration Corrections

Release 0.2 aligns the input-building and readout paths with the research
implementation. Earlier snapshots were **not token-for-token equivalents**:
they retained sentence whitespace/oversize sentences, simplified Echo and HTP
templates, captured the final layer before RMSNorm, and exposed extra context
to composition prompts.

In particular, Mistral Echo uses the final **post-RMSNorm** output, not layer
`-3`. Some historical LLaMA HTP summary rows also mislabeled the effective
readout. The presets and [reproducibility notes](docs/reproducibility.md)
document the original JSON settings, including the unequal HTP readouts in
one historical comparison. Do not treat that comparison as a matched-layer
component ablation.

These corrections establish an audited protocol; they do not claim that the
entire 24-configuration table has been rerun on every hardware/software
combination. HTP's historical random slot vectors were not preserved; new
runs use a recorded deterministic seed.
Targeted full-dataset and long-input check results are documented in
[release validation](docs/validation.md).

## Method

1. Strip and tokenize spaCy sentences; pack them to a real-token budget.
   Oversize sentences are split into token-sized fragments.
2. Use the suffix `\nBrief summary:"`, with no prefix and no generated text.
3. Isolate each suffix to its own chunk; real tokens never read suffixes.
4. Softmax each layer/head attention row over real candidates, take the
   token-wise maximum, then L1-normalize within the chunk.
5. Keep tokens with `score >= ratio / chunk_length`, keeping at least one.
6. Mean-pool all selected real tokens without weights, then L2-normalize once.

Position IDs remain continuous. Echo/HTP compositions preserve the complete
parent input and append selector prompts after it. Details and invariants are
in [the method specification](docs/method.md).

## Data

The four LongEmbed datasets are pinned to revision
`6e346642246bfb4928c560ee08640dc84d074e8c`. The fifth task,
`LongBench-MultiFieldQA-all150-dedup`, loads pinned original LongBench data and
preserves all 150 queries while deduplicating identical contexts to 112
documents. It is **not** the 30-query LoCo subset. No `@8k` filtering or HTML
cleanup is performed.

For custom local data, provide `queries.jsonl` (`qid`, `text`), `corpus.jsonl`
(`doc_id`, `text`) and `qrels.jsonl` (`qid`, `doc_id`, `score`):

```bash
scsp-eval --preset mistral/8192/scsp \
  --datasets MyTask --local-dataset MyTask=/path/to/data
```

## Custom Experiments

Existing YAML files and the `scout-eval` command remain supported. The Python
import path `scout_embedding` and legacy `scout` configuration section are
retained for compatibility; `scsp`, `echo_scsp`, and `htp_scsp` are accepted
method aliases in YAML.

```bash
scsp-eval --config configs/scout.yaml
pytest
ruff check src tests
ruff format --check src tests
```

Code is organized into `chunking`, `input_construction`, `attention_scoring`,
`token_selection`, `selective_pooling`, model integration, and independent
`baselines` modules. `presets.py` holds the audited table settings. No weights,
private experiment history, machine paths, or credentials are distributed.
See [NOTICE.md](NOTICE.md) for baseline attribution and licensing boundaries.
