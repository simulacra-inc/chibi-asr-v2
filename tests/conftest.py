import pytest
import torch

from chibi_asr_v2 import config as C
from chibi_asr_v2 import convert, load
from chibi_asr_v2.model import Model

TOKENS = ["<blank>", "<unk>", "あ", "い", "う", "A", "！", "えー、"]


def tiny_config():
    stack = lambda downsample, dim, kernel: C.Stack(dim=dim, downsample=downsample, layers=1, heads=2,
                                                    feedforward=[24, 32, 40], nonlin_attention=dim * 3 // 4,
                                                    kernel=kernel)
    network = C.Network(embed_channels=[2, 4, 8], convnext_hidden=16, convnext_kernel=7,
                        stacks=[stack(1, 16, 7), stack(2, 32, 31), stack(8, 24, 5), stack(1, 32, 7)],
                        query_head_dim=8, value_head_dim=4, pos_head_dim=4, pos_dim=16, output_downsample=2,
                        predictor_dim=16, predictor_context=2, predictor_group=4, joiner_dim=16,
                        swoosh_l=C.Swoosh(4.0, 0.08, 0.035), swoosh_r=C.Swoosh(1.0, 0.08, 0.313261687))
    return C.Config(format=C.FORMAT, model=C.MODEL, name="tiny", version="0", license="Apache-2.0", source={}, data=[],
                    audio=convert.AUDIO, network=network, stream=C.Streaming(chunk=16, left=32),
                    decoding=convert.DECODING, fillers=["えー、"],
                    filler_before=convert.FILLER_BEFORE, tokens=TOKENS)


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    """A randomly initialised tiny checkpoint, loaded, that writes a token on many frames."""
    torch.manual_seed(1)
    config = tiny_config()
    model = Model(config)
    for p in model.parameters():       # spread wider than PyTorch's start, so that the audio decides the tokens
        p.mul_(1.5)
    folder = tmp_path_factory.mktemp("tiny")
    C.write(folder, config, model.state_dict())
    rec = load(folder)
    rec.folder = folder
    return rec


@pytest.fixture(scope="session")
def noise():
    """5.3 s whose loudness changes, as samples"""
    g = torch.Generator().manual_seed(0)
    n = 85000
    loud = 1 + torch.sin(torch.arange(n) / 3000)
    return (torch.randn(n, generator=g) * 0.1 * loud).numpy()
