# Changelog

## 0.2.0

- Add 24 audited main-table presets and a working `scsp-eval` entry point.
- Correct final-layer readout to use post-RMSNorm representations.
- Align sentence whitespace handling, oversize splitting, Echo templates,
  HTP marked-string tokenization, text-piece limits and slot initialization.
- Isolate Echo prompts from the first copy and HTP prompts from unowned B-PST.
- Use FP32 scoring and pooling accumulation; retain efficient SDPA on older GPUs.
- Load the complete all150-dedup MultiFieldQA task and use TREC evaluation.
- Record versions, physical lengths, timing, peak memory and deterministic HTP seed.
- Document historical LLaMA HTP layer-label errors and the unmatched-layer caveat.
- Preserve legacy Python imports, YAML configurations and `scout-eval`.

Earlier snapshots, including `1fe539bb339321c03313425cea3cb679c16b0cec`,
were independent simplified implementations, not token-exact research runners.
