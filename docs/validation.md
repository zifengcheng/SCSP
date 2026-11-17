# Release 0.2 Validation

## Complete Dataset Checks

The following cells evaluated all 336 queries against all 336 SummScreenFD
documents using the exact mainline Mistral snapshot, FP16 weights, SDPA and
the updated main-table presets. nDCG@10 is shown as a percentage.

| Preset | Historical reference | Updated code | Difference (points) |
|---|---:|---:|---:|
| `mistral/512/echo` | 32.3641 | 32.4030 | +0.0389 |
| `mistral/512/echo_scsp` | 40.4755 | 40.5739 | +0.0984 |

These are targeted checks for the previously discrepant Echo cases, not a
rerun of the entire two-model table. The environment used PyTorch 2.6.0,
Transformers 4.55.2, spaCy 3.8 and `en_core_web_sm` 3.8.0 on a V100.

## Long-Input and Research Parity Checks

For a long QMSum document, the updated sentence chunk IDs exactly matched the
research builder. HTP's complete input IDs, PST/B-PST positions, block-end
indices and real-text pooling mask also matched the research parser.

Both 8192-limit compositions completed real-model forwards and returned
finite, L2-normalized 4096-dimensional embeddings:

| Path | Retained real tokens | HTP text-piece tokens | Physical tokens |
|---|---:|---:|---:|
| Vanilla+SCSP | 8192 | not applicable | 8295 |
| HTP+SCSP | 7848 | 8192 | 8634 |

These last two checks used one document and do not report dataset nDCG.
The all150-dedup converter was additionally checked against the complete
research queries, corpus IDs/text and qrels: 150 queries, 112 documents and
150 judgments matched exactly.

## Automated Tests

The CPU suite covers tiny Mistral/LLaMA readouts, score and pooling precision,
chunking, complete Echo inputs, HTP text-piece limits and rewiring,
prompt-local slot visibility, deterministic/model-specific slot initialization,
scoped SDPA compatibility, all 24 presets, data conversion and output safety.
Run it with `pytest`; it needs no downloaded model weights.
