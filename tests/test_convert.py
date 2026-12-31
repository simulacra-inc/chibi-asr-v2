import json

import pytest
import torch

from chibi_asr_v2 import convert, load
from chibi_asr_v2.config import read
from chibi_asr_v2.model import Model

VOCABULARY = ["<blank>", "<unk>", "あ", "い"]
MODEL_CONFIG = dict(
    vocab_size=len(VOCABULARY) + len(convert.FILLERS), num_encoder_layers=(1, 2), downsampling_factor=(1, 2),
    feedforward_dim=(32, 64), num_heads=(2, 4), encoder_dim=(16, 32), encoder_unmasked_dim=(16, 16),
    cnn_module_kernel=(7, 5), query_head_dim=8, value_head_dim=4, pos_head_dim=4, pos_dim=16, decoder_dim=16,
    joiner_dim=16, context_size=2, feature_dim=80, causal=True, chunk_size=(16, -1), left_context_frames=(64, -1),
    tie=False)


@pytest.fixture
def lab(tmp_path):
    """A lab checkpoint of a tiny model with the tensors only training uses, and its vocabulary."""
    torch.manual_seed(0)
    vocab = MODEL_CONFIG["vocab_size"]
    embed = lambda name, dim: {f"{name}.weight": torch.randn(vocab, dim), f"{name}.bias": torch.randn(vocab)}
    shape = torch.nn.Module()
    shape.config = type("Shape", (), dict(network=convert.network(MODEL_CONFIG), audio=convert.AUDIO,
                                          tokens=range(vocab)))
    model = {k: torch.randn_like(v) for k, v in Model(shape.config).state_dict().items()}
    frontend = {k: model.pop(f"frontend.{k}") for k in ("mean", "std")}
    unused = embed("simple_am_proj", 32) | embed("simple_lm_proj", 16) | embed("ctc_output.1", 32) | {
        "encoder.encoders.0.layers.0.bypass_scale": torch.randn(16),
        "encoder.encoders.1.encoder.layers.1.bypass_scale": torch.randn(32)}
    path, vocabulary = tmp_path / "lab.pt", tmp_path / "vocab.json"
    vocabulary.write_text(json.dumps(VOCABULARY, ensure_ascii=False), encoding="utf-8")

    def save(extra={}, **config):
        torch.save(dict(model=model | unused | extra, frontend=frontend, model_config=MODEL_CONFIG | config), path)
        return path, vocabulary
    save.kept = model | {f"frontend.{k}": v for k, v in frontend.items()}
    return save


def test_every_tensor_inference_uses_is_kept_as_it_is(lab, tmp_path):
    convert.convert(*lab(), tmp_path / "out")
    config, state = read(tmp_path / "out")
    assert state.keys() == lab.kept.keys()
    assert all(torch.equal(state[k], v) for k, v in lab.kept.items())
    assert load(tmp_path / "out").text([2, 4, 3], fillers=True) == "あ" + convert.FILLERS[0] + "い"


def test_a_model_this_package_does_not_compute_is_refused(lab, tmp_path):
    with pytest.raises(RuntimeError):
        convert.convert(*lab({"encoder.new": torch.zeros(1)}), tmp_path / "out")
    for change in (dict(tie=True), dict(causal=False), dict(vocab_size=99)):
        with pytest.raises(ValueError):
            convert.convert(*lab(**change), tmp_path / "out")
    assert not (tmp_path / "out").exists()
