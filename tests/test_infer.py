import dataclasses

import numpy as np
import pytest
import torch

from chibi_asr_v2.infer import without_fillers
from chibi_asr_v2.words import token_ids


def test_a_stream_gives_the_same_text_for_samples_in_any_sizes(tiny, noise):
    want = torch.cat([c.out for c in tiny.chunks(tiny.log_mel(noise))])
    for options in (dict(beam=1), dict(beam=4, words=["いう"])):
        results = []
        for size in (1000, 7777, len(noise)):
            stream = tiny.stream(**options)
            texts = [t for i in range(0, len(noise), size) for t in stream.accept(noise[i:i + size])]
            results.append((texts, stream.finish(), stream.tokens))
        assert results[0] == results[1] == results[2]
        search = tiny.search("stream", **options)
        search.advance(want)
        assert results[0][2] == search.tokens != []


def test_a_chunk_is_written_once_its_samples_and_those_ahead_have_come(tiny, noise):
    # A chunk is 32 log-mel frames and 13 ahead; the last window ends at sample 44 * 160 + 400.
    stream = tiny.stream()
    assert stream.accept(noise[:7439]) == []
    assert len(stream.accept(noise[7439:7440])) == 1
    assert len(stream.accept(noise[7440:7440 + 5120 * 2])) == 2


def test_greedy_streaming_only_adds_to_its_text(tiny, noise):
    stream = tiny.stream(beam=1)
    texts = stream.accept(noise) + [stream.finish()]
    assert all(b.startswith(a) for a, b in zip(texts, texts[1:])) and len(set(texts)) > 3


def test_streaming_chunks_do_not_depend_on_later_audio_and_full_context_does(tiny):
    feats = torch.randn(32 * 6 + 13, 80, generator=torch.Generator().manual_seed(0))
    changed = feats.clone()
    changed[32 * 3 + 13:] += 1.0
    a, b = tiny.chunks(feats), tiny.chunks(changed)
    assert all(torch.equal(x.out, y.out) for x, y in zip(a[:3], b[:3]))
    assert not torch.allclose(a[3].out, b[3].out)
    assert not torch.allclose(tiny.encode(feats).out[:8], tiny.encode(changed).out[:8])


def test_the_flush_reads_the_tail_and_then_silence_to_the_chunks_end(tiny):
    for frames in (0, 1, 44, 45, 77, 100):
        feats = torch.randn(frames, 80)
        chunks = tiny.chunks(feats)
        assert len(chunks) == -(-(frames + tiny.config.decoding.tail) // 32)
        longer = tiny.chunks(torch.cat([feats, tiny.silence.expand(32, -1)]))
        for x, y in zip(chunks, longer):
            torch.testing.assert_close(x.out, y.out)


def test_recognize_reads_silence_after_the_audio(tiny, noise):
    r = tiny.recognize(noise, beam=1)
    search = tiny.search("full", beam=1)
    search.advance(tiny.encode(tiny.log_mel(np.concatenate([noise, np.zeros(43 * 160, np.float32)]))).out)
    assert r.tokens == search.tokens != []


def test_audio_shorter_than_a_window_is_recognized(tiny):
    for samples in ([], [0.0] * 399):
        samples = np.array(samples, np.float32)
        assert isinstance(tiny.recognize(samples).text, str)
        stream = tiny.stream()
        assert stream.accept(samples) == []
        stream.finish()


def test_fillers_are_written_or_left_out(tiny):
    tokens = [7, 2, 7, 3]
    assert tiny.text(tokens, fillers=True) == "えー、あえー、い"
    assert tiny.text(tokens, fillers=False) == "あい"
    assert token_ids("あい", tiny.config.tokens) == [2, 3]


def test_a_spelled_filler_is_left_out_only_where_its_token_could_stand():
    fillers, before = ["えー、", "あの、", "あのー、"], "、。？！"
    spelled = lambda text: without_fillers(list(text), fillers, before)      # one character a token, no filler token
    assert spelled("あの、あのー、今日は、えー、晴れ。えー、") == "今日は、晴れ。"
    assert spelled("あの、本を読んだ") == "本を読んだ"
    assert spelled("その本の、あの店で") == "その本の、あの店で"
    assert spelled("見たあの、店") == "見たあの、店"
    assert spelled("えー") == "えー"
    # After a filler token, as after its 、: 今日は, the token えー、, then えー、 spelled.
    assert without_fillers([*"今日は", "えー、", *"えー、晴れ"], fillers, before) == "今日は晴れ"


def test_settings_come_from_the_config_and_a_missing_one_is_refused(tiny):
    for mode in ("stream", "full"):
        for chosen in tiny.config.decoding.searches:
            assert tiny.search(mode, beam=chosen.beam).blank_penalty == getattr(chosen.blank_penalty, mode)
    default = tiny.search("full")
    assert default.beam == tiny.config.decoding.beam
    assert tiny.search("full", beam=8, words=["あ"]).dictionary.final(1) == -tiny.config.decoding.searches[2].word_score
    with pytest.raises(ValueError):
        tiny.search("full", beam=3)
    with pytest.raises(ValueError):
        tiny.search("full", beam=1, words=["あ"])
    assert tiny.search("full", beam=3, blank_penalty=0.0, words=["あ"], word_score=2.0).dictionary.final(1) == -2.0


def test_what_cannot_be_read_is_refused(tiny, noise):
    for bad in ((noise * 32767).astype(np.int16), np.stack([noise, noise])):
        with pytest.raises(ValueError):
            tiny.recognize(bad)
    with pytest.raises(TypeError):
        tiny.stream(words="あい")
    stream = tiny.stream()
    stream.finish()
    with pytest.raises(ValueError):
        stream.accept(noise)
    with pytest.raises(ValueError):
        stream.finish()
