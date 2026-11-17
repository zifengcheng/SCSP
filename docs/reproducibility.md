# Reproducing the Main Comparison Tables

## Audited Presets

Use `scsp-eval --preset MODEL/LENGTH/METHOD`. For custom modifications, first
save `--print-config`, then adjust only the intended variable. Every method
row uses the same alpha across the five datasets, not a per-dataset optimum.
All lengths below retain the original research truncation convention.

| Model | Limit | Chunk | Alpha: Vanilla / Echo / HTP compositions | Vanilla / +SCSP | Echo / +SCSP | HTP / HTP+SCSP |
|---|---:|---:|---|---|---|---|
| Mistral-v0.3 | 512 | 256 | 1.25 / 1.0 / 1.25 | -3 | final post-norm | -3 / -3 |
| Mistral-v0.3 | 8192 | 512 | 1.75 / 1.5 / 2.5 | -3 | final post-norm | -3 / -3 |
| LLaMA-3.1 | 512 | 256 | 1.75 / 1.5 / 2.0 | -6 | -3 | **-2 / -2** |
| LLaMA-3.1 | 8192 | 512 | 2.5 / 2.5 / 2.25 | -6 | -3 | **-3 / -2** |

### Historical Layer-Label Correction

Some LLaMA HTP summaries labeled all HTP readouts `-3`. Original metric JSONs
actually recorded `early_exit=2` for HTP/HTP+SCSP at 512 and for HTP+SCSP at
8192. The research code interpreted this as `hidden_states[-2]`. HTP-only at
8192 was a separate multilayer run, with `hidden_states[-3]` selected.

The table above preserves these historical settings, rather than silently
changing the numbers. Consequently the historical LLaMA 8192 HTP improvement
also changes the readout layer: it is not a matched-layer SCSP-only ablation.
For a controlled follow-up, explicitly use the same readout on both methods
and report that as a new experiment.

## Input and Selection Protocol

- SCSP: `en_core_web_sm` parser; strip text and each sentence; tokenize each
  sentence without special tokens; greedily pack sentences to 256/512 tokens;
  split oversize sentences; truncate only the document tail.
- Prefix is empty. Suffix is the exact Python string `'\nBrief summary:"'`.
  It has one newline and a trailing ASCII quote. Its final token is the one
  anchor; no summary generation is performed.
- Local/chunk-direct isolation, continuous physical position IDs, all layers
  and heads, row softmax over real candidates, max aggregation followed by
  chunk-wise L1. Threshold is `alpha/N`, with `>=` and minimum keep of one.
- Selected tokens from all chunks are mean-pooled together without score
  weights or intermediate chunk normalization; then document L2 normalization.
- Query follows the parent method without SCSP selection. It uses the same
  output layer as the document. Corpus receives no retrieval instruction.
- No chat template, overlap, RoPE override, NTK interpolation, `@8k` filter,
  HTML stripping or reduced-length fallback is introduced.
- HTP: K=1, zero-based rewiring `[1,7)`, whole-document marked-string
  tokenization, reference layout, and final endpoint `text_end_idx-1`.
- BOS, instruction, EOS, PST/B-PST, suffixes and padding are not pooled.

## Templates and Limits

Vanilla query prefix is `Retrieve the relevant document Text:` without a
trailing space, tokenized separately from the raw query. SCSP queries use
the same plain parent readout.

Echo templates are assembled from separately tokenized pieces:

```text
query: BOS + "Retrieve relevant document." + " Query: "
       + query + " Query again: " + query + " " + EOS
doc:   BOS + " " + body + body + " " + EOS
```

Only the second occurrence is pooled or selected. Every copy receives the
complete 512/8192-token body budget; 8192 Echo therefore has a physical input
around 16.4K, not two halves inside a single 8192 total-token budget.

HTP first builds the entire PST-interleaved text string, including its
historical punctuation completion. That marked piece is limited to 512/8192
tokens; retained PSTs determine the front B-PST count. BOS, instruction, EOS
and selection prompts are outside this limit. This differs intentionally
from Vanilla/Echo's body-token convention.

HTP query prefix mode is `legacy_append_text` for Mistral and `literal` for
LLaMA. The former preserves the research runner's historical Text-label
construction rather than silently replacing it with a different natural
language template. Read `baselines/htp.py::htp_prefix` for its exact tokens.

Echo/HTP composition prompts are appended after the complete parent input,
not interleaved into its real tokens. This preserves parent token positions.
Their direct visibility is restricted to their owned second-copy chunk or
HTP chunk and its associated PST/B-PST slots.

## Checkpoints, Data and Numerics

Mistral is pinned to
`mistralai/Mistral-7B-Instruct-v0.3@c170c708c41dac9275d15a8fff4eca08d52bab71`.
The original LLaMA checkpoint was a local copy, without a recorded Hub commit.
The preset uses `meta-llama/Llama-3.1-8B-Instruct`; `--model-path` can point to
the existing checkpoint. An exact historical LLaMA weight revision cannot
be inferred from the model name alone.

The four LongEmbed tasks use
`dwzhu/LongEmbed@6e346642246bfb4928c560ee08640dc84d074e8c`:

| Task | Queries | Documents | Positive judgments |
|---|---:|---:|---:|
| QMSum | 1527 | 197 | 1527 |
| 2WikiMultihopQA | 300 | 300 | 300 |
| SummScreenFD | 336 | 336 | 336 |
| NarrativeQA | 10449 | 355 | 10449 |
| MultiFieldQA all150-dedup | 150 | 112 | 150 |

The MultiFieldQA source is `zai-org/LongBench` revision
`36dca87b51c492bf896705ab6953d3a6141dd012`, file
`multifieldqa_en/test-00000-of-00001.parquet`. All queries are retained;
byte-identical contexts share a document ID. This is not the LoCo subset.
The evaluator uses `pytrec_eval`, including its tie handling. Missing tasks
must not be omitted from a five-task average without explicitly labeling it.

Presets use FP16 model weights, SDPA, FP32 explicit QK/softmax and pooling
accumulation. This avoids FP16 sum overflow and the lack of native BF16
support on older GPUs. Historical Mistral metadata sometimes said BF16;
the corrected implementation does not promise bitwise equality to those
old numerical paths. Pre-Ampere SDPA explicitly expands GQA KV inside a
scoped compatibility context, without changing the attention definition.

Corpus batch size is 1. Query batch size is normally 16, except LLaMA Echo
at 512 and Echo+SCSP at both lengths, which use 8. Versions and parameters
are saved with each result. The tested dependency versions include PyTorch
2.6.0, Transformers 4.55.2 and `en_core_web_sm` 3.8.0.

### HTP Slot Initialization

Mistral uses reserved token IDs 10/11 and the research mean+covariance
initialization of those rows. LLaMA registers named slots, resizes the
embedding table with Hugging Face's `mean_resizing=True`, and keeps the
resized samples unchanged. It must not receive Mistral's manual initializer
or have its slots overwritten by a pure vocabulary mean. The diagonal-normal
manual branch is only used for large padded vocabularies that need it.
Historical slot samples and their RNG state were not saved, so they cannot
be recovered exactly. New configurations record `htp.slot_seed=0` and use
an isolated generator. Sweeping this seed constitutes new runs, not recovery
of a missing original random sample.

## Validation and Scope

Tests cover final post-norm readout on tiny Mistral and LLaMA models, FP16
pooling overflow, FP32 scoring under autocast, sentence-boundary behavior,
HTP whole-piece truncation and endpoint semantics, slot initialization,
composition masks, all 24 presets and the MultiFieldQA conversion.

Reproducibility fixes are not a claim of having rerun the full published
matrix. For discrepancies, start with one cell and compare token IDs, chunk
and anchor positions, masks, score distributions and selected indices before
changing multiple hyperparameters. Keep the complete result JSON, package
versions and the exact commit used. Existing result files are not overwritten
unless `--overwrite` is passed.
