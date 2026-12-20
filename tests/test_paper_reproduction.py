from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import LlamaConfig, LlamaModel, MistralConfig, MistralModel

from scout_embedding import chunking
from scout_embedding.attention_scoring import scaled_dot_product_logits
from scout_embedding.baselines.htp import (
    build_htp_layout,
    ensure_htp_tokens,
    htp_text_piece,
)
from scout_embedding.config import ExperimentConfig, ModelConfig, ScoutConfig
from scout_embedding.data import multifieldqa_retrieval
from scout_embedding.input_construction import build_prompt_isolation_mask
from scout_embedding.modeling import HiddenCapture, LongContextEmbeddingEncoder
from scout_embedding.presets import paper_config
from scout_embedding.selective_pooling import masked_mean, normalized_masked_mean


@pytest.mark.parametrize(
    "config_type,model_type", [(MistralConfig, MistralModel), (LlamaConfig, LlamaModel)]
)
@pytest.mark.parametrize("layer", [-1, -3])
def test_readout_is_transformers_hidden_state(config_type, model_type, layer):
    torch.manual_seed(0)
    model = model_type(
        config_type(
            vocab_size=40,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=4,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=128,
        )
    ).eval()
    capture = HiddenCapture(model, layer)
    with torch.inference_mode():
        output = model(input_ids=torch.tensor([[1, 4, 5, 6]]), output_hidden_states=True)
    assert torch.equal(capture.hidden, output.hidden_states[layer])
    capture.remove()


def test_fp16_pooling_does_not_overflow_before_float_conversion():
    hidden = torch.full((1, 4096, 2), 32.0, dtype=torch.float16)
    mask = torch.ones((1, 4096), dtype=torch.bool)
    assert masked_mean(hidden, mask).dtype == torch.float32
    assert torch.equal(masked_mean(hidden, mask), torch.full((1, 2), 32.0))
    assert torch.isfinite(normalized_masked_mean(hidden, mask)).all()


def test_logits_remain_fp32_inside_outer_autocast():
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = scaled_dot_product_logits(torch.ones(2, 1, 4), torch.ones(2, 7, 4))
    assert logits.dtype == torch.float32
    assert torch.equal(logits, torch.full((2, 1, 7), 2.0))


class CharacterTokenizer:
    bos_token_id = 1
    eos_token_id = 2

    def encode(self, text, add_special_tokens=False):
        ids = [ord(c) + 3 for c in text]
        return [self.bos_token_id, *ids] if add_special_tokens else ids

    def decode(self, ids):
        return "<PST>" if ids == [9] else ""


def test_sentence_chunking_strips_whitespace_and_splits_oversize(monkeypatch):
    sentences = [SimpleNamespace(text=" one.  "), SimpleNamespace(text="two three.\n")]
    calls = []

    def nlp(text):
        calls.append(text)
        return SimpleNamespace(sents=sentences)

    monkeypatch.setattr(chunking, "load_spacy_pipeline", lambda name: nlp)
    tokenizer = CharacterTokenizer()
    chunks = chunking.sentence_budget_chunks("  one.  two three.\n", tokenizer, 6)
    assert calls == ["one.  two three."]
    assert [len(c.token_ids) for c in chunks] == [4, 6, 4]
    assert [c.oversize for c in chunks] == [False, True, True]
    assert [t for c in chunks for t in c.token_ids] == tokenizer.encode(
        "one."
    ) + tokenizer.encode("two three.")


def test_htp_tokenizes_one_pst_interleaved_string(monkeypatch):
    from scout_embedding.baselines import htp

    nlp = lambda text: SimpleNamespace(
        sents=[SimpleNamespace(text="Alpha"), SimpleNamespace(text="Beta?")]
    )
    monkeypatch.setattr(htp, "load_spacy_pipeline", lambda name: nlp)
    result = htp_text_piece("Alpha Beta?", CharacterTokenizer(), 9)
    assert result == CharacterTokenizer().encode("<PST> Alpha. <PST> Beta?")


def test_htp_limits_text_piece_including_pst_and_keeps_exclusive_end_fix():
    htp = build_htp_layout(
        [],
        bos_token_id=1,
        pst_token_id=2,
        bpst_token_id=3,
        text_piece_token_ids=[2, 10, 11, 2, 12, 13],
        max_body_tokens=4,
        eos_token_id=9,
    )
    assert htp.model_input.input_ids == (1, 3, 3, 2, 10, 11, 2, 9)
    assert htp.text_piece_tokens == 4
    assert sum(htp.model_input.body_mask) == 2
    assert htp.block_end_positions == (5, 6)
    assert not htp.model_input.body_mask[-1]


def test_htp_local_prompt_cannot_read_other_bpst_and_splits_long_blocks():
    htp = build_htp_layout(
        [[10, 11, 12, 13, 14], [15, 16]],
        bos_token_id=1,
        pst_token_id=2,
        bpst_token_id=3,
        max_body_tokens=20,
        scout_chunk_size=2,
        compression_prompt_token_ids=[8, 9],
    )
    layout = htp.model_input
    assert [len(s.candidate_positions) for s in layout.chunks] == [2, 2, 1, 2]
    mask = build_prompt_isolation_mask(
        layout, scope="local", dtype=torch.float32, device="cpu"
    )[0, 0]
    first = layout.chunks[0].anchor_end - 1
    assert mask[first, htp.bpst_positions[0]] == 0
    assert mask[first, htp.bpst_positions[1]] < 0
    assert layout.common_prefix_end == 1
    cumulative = build_prompt_isolation_mask(
        layout, scope="cumulative", dtype=torch.float32, device="cpu"
    )[0, 0]
    last = layout.chunks[-1].anchor_end - 1
    assert cumulative[last, htp.bpst_positions[0]] == 0
    assert mask[last, htp.bpst_positions[0]] < 0
    body = torch.tensor(layout.body_mask)
    assert torch.equal(mask[body], cumulative[body])


def test_echo_parent_template_and_scout_mask_preserve_repetition():
    encoder = LongContextEmbeddingEncoder.__new__(LongContextEmbeddingEncoder)
    encoder.config = ExperimentConfig(
        method="echo_scout",
        model=ModelConfig(max_body_tokens=8),
        scout=ScoutConfig(chunking="fixed", chunk_size=2),
    )
    encoder.tokenizer = CharacterTokenizer()
    tok = encoder.tokenizer.encode
    layout = encoder._echo_layout("abcd")
    assert list(layout.input_ids) == [1] + tok(" ") + tok("abcd") * 2 + tok(" ") + [2]
    query = encoder._echo_layout("abcd", instruction="ignored generic instruction")
    assert list(query.input_ids) == [1] + tok("Retrieve relevant document.") + tok(
        " Query: "
    ) + tok("abcd") + tok(" Query again: ") + tok("abcd") + tok(" ") + [2]
    combined = encoder._scout_input("abcd", parent="echo")
    mask = build_prompt_isolation_mask(
        combined, scope="local", dtype=torch.float32, device="cpu"
    )[0, 0]
    anchor = combined.chunks[0].anchor_end - 1
    assert mask[anchor, 2] < 0  # first document copy is not common prefix
    assert mask[anchor, combined.chunks[0].candidate_positions[0]] == 0
    assert mask[anchor, combined.chunks[1].candidate_positions[0]] < 0
    assert combined.input_ids[: len(layout.input_ids)] == layout.input_ids


@pytest.mark.parametrize("model", ["mistral", "llama"])
@pytest.mark.parametrize("length", [512, 8192])
@pytest.mark.parametrize(
    "method", ["vanilla", "scsp", "echo", "echo_scsp", "htp", "htp_scsp"]
)
def test_all_main_table_presets_are_explicit(model, length, method):
    cfg = paper_config(f"{model}/{length}/{method}")
    assert cfg.model.dtype == "float16"
    assert cfg.scout.chunk_size == (256 if length == 512 else 512)
    assert len(cfg.evaluation.datasets) == 5
    assert cfg.htp.sentences_per_block == 1
    assert (cfg.htp.rewiring_start, cfg.htp.rewiring_end) == (1, 7)
    if model == "llama" and method.startswith("htp"):
        assert cfg.model.readout_layer == (
            -2 if length == 512 or method == "htp_scsp" else -3
        )
    if model == "mistral" and method.startswith("echo"):
        assert cfg.model.readout_layer == -1
    assert cfg.scout.compression_prompt == '\nBrief summary:"'
    assert not cfg.model.name_or_path.startswith("/")


def test_multifieldqa_preserves_queries_and_only_deduplicates_identical_contexts():
    data = multifieldqa_retrieval(
        [
            {"input": "q1", "context": "doc"},
            {"input": "q2", "context": "doc"},
            {"input": "q3", "context": "doc "},
        ]
    )
    assert (len(data.queries), len(data.corpus), len(data.qrels)) == (3, 2, 3)
    assert data.qrels["multifieldqa_query_000"] == data.qrels["multifieldqa_query_001"]


def test_reserved_mistral_slots_use_seeded_distribution_not_vocab_mean():
    class TinyVocabulary(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="mistral")
            self.embeddings = nn.Embedding(32, 8)
            with torch.no_grad():
                self.embeddings.weight[10:12] = 0

        def get_input_embeddings(self):
            return self.embeddings

    tokenizer = SimpleNamespace(convert_ids_to_tokens=lambda i: f"[control_{i - 2}]")
    torch.manual_seed(7)
    a, b = TinyVocabulary(), TinyVocabulary()
    b.load_state_dict(a.state_dict())
    state = torch.random.get_rng_state()
    assert ensure_htp_tokens(tokenizer, a, seed=4) == (10, 11)
    ensure_htp_tokens(tokenizer, b, seed=4)
    assert torch.equal(a.embeddings.weight, b.embeddings.weight)
    assert torch.equal(state, torch.random.get_rng_state())
    assert not torch.equal(a.embeddings.weight[10], a.embeddings.weight[11])


def test_cli_print_config_does_not_load_model(monkeypatch, capsys):
    import json

    from scout_embedding.cli import main

    monkeypatch.setattr(
        "sys.argv", ["scsp-eval", "--preset", "llama/512/htp_scsp", "--print-config"]
    )
    main()
    config = json.loads(capsys.readouterr().out)
    assert config["model"]["readout_layer"] == -2
    assert config["scout"]["selection_ratio"] == 2.0


def test_llama_keeps_hf_mean_resizing_rows_without_manual_reinitialization():
    class Tokenizer:
        def add_special_tokens(self, tokens):
            assert tokens["additional_special_tokens"] == ["<PST>", "<B-PST>"]

        def convert_tokens_to_ids(self, token):
            return {"<PST>": 32, "<B-PST>": 33}[token]

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="llama")
            self.embeddings = nn.Embedding(32, 8)

        def get_input_embeddings(self):
            return self.embeddings

        def resize_token_embeddings(self, size, mean_resizing):
            assert size == 34 and mean_resizing
            before = self.embeddings.weight.detach().clone()
            self.embeddings = nn.Embedding(size, 8)
            with torch.no_grad():
                self.embeddings.weight[:32] = before
                self.embeddings.weight[32:] = 0.123

    model = Model()
    rng = torch.random.get_rng_state()
    assert ensure_htp_tokens(Tokenizer(), model, seed=5) == (32, 33)
    assert torch.equal(model.embeddings.weight[32:], torch.full((2, 8), 0.123))
    assert torch.equal(rng, torch.random.get_rng_state())


def test_sdpa_compatibility_context_restores_helper_after_failure(monkeypatch):
    from transformers.integrations import sdpa_attention

    from scout_embedding.compatibility import expanded_sdpa_kv

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (7, 0))
    original = sdpa_attention.use_gqa_in_sdpa
    with pytest.raises(RuntimeError), expanded_sdpa_kv(torch.device("cuda:0")):
        assert sdpa_attention.use_gqa_in_sdpa(None, None) is False
        raise RuntimeError("simulated forward failure")
    assert sdpa_attention.use_gqa_in_sdpa is original


def test_minimum_keep_is_capped_by_actual_chunk_length():
    from scout_embedding.token_selection import select_above_uniform_attention

    selected = select_above_uniform_attention(torch.tensor([0.4, 0.6]), ratio=9, min_keep=8)
    assert selected.tolist() == [True, True]


def test_cli_protects_existing_results_before_loading_weights(monkeypatch, tmp_path):
    from scout_embedding import cli

    (tmp_path / "SummScreenFD.json").write_text('{"previous": true}')
    monkeypatch.setattr(
        "sys.argv",
        [
            "scsp-eval",
            "--preset",
            "mistral/512/echo",
            "--datasets",
            "SummScreenFD",
            "--output-dir",
            str(tmp_path),
        ],
    )
    monkeypatch.setattr(
        cli,
        "LongContextEmbeddingEncoder",
        lambda *a, **kw: pytest.fail("must not load weights"),
    )
    with pytest.raises(FileExistsError):
        cli.main()
    assert (tmp_path / "SummScreenFD.json").read_text() == '{"previous": true}'
