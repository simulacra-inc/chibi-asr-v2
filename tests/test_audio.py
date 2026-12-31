import numpy as np
import torch

from chibi_asr_v2.audio import Frontend
from chibi_asr_v2.convert import AUDIO


def test_a_tone_is_loudest_in_the_band_around_its_frequency():
    frontend = Frontend(AUDIO)
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    for hz in (300, 1000, 5000):
        wav = torch.sin(2 * torch.pi * hz * torch.arange(1600) / 16000)
        band = int(frontend(wav)[3].argmax())
        centre = (mel(hz) - mel(20)) / (mel(8000) - mel(20)) * (AUDIO.n_mels + 1) - 1
        assert abs(band - centre) <= 1


def test_frames_are_whole_windows_and_do_not_depend_on_what_follows():
    frontend = Frontend(AUDIO)
    wav = torch.randn(3000)
    assert [frontend.frames_of(n) for n in (0, 399, 400, 559, 560)] == [0, 0, 1, 1, 2]
    whole = frontend(wav)
    assert len(whole) == frontend.frames_of(3000)
    torch.testing.assert_close(frontend(wav[:400 + 160 * 4]), whole[:5])
