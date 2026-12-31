import wave

import numpy as np
import pytest

from chibi_asr_v2.cli import main


def write(path, samples, rate=16000):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((samples * 32767).astype("<i2").tobytes())
    return str(path)


def test_recognize_prints_what_the_package_recognizes(tiny, noise, tmp_path, capsys):
    path = write(tmp_path / "a.wav", noise)
    (tmp_path / "words.txt").write_text("いう\n\nあ\n", encoding="utf-8")
    samples = (noise * 32767).astype(np.int16).astype(np.float32) / 32768

    def printed(*options):
        main(["recognize", str(tiny.folder), path, *options])
        return capsys.readouterr().out.splitlines()

    assert printed() == [f"{path}\t{tiny.recognize(samples).text}"]
    want = tiny.recognize(samples, beam=4, words=["いう", "あ"], word_score=3.0, fillers=False).text
    assert printed("--beam", "4", "--words", str(tmp_path / "words.txt"), "--word-score", "3",
                   "--no-fillers") == [f"{path}\t{want}"]
    stream = tiny.stream(beam=1)
    texts = stream.accept(samples)
    lines = printed("--stream", "--partial", "--beam", "1")
    assert [line.split("\t")[2] for line in lines[:-1]] == [t for a, t in zip(["", *texts], texts) if a != t]
    assert lines[-1] == f"{path}\t{stream.finish()}"


def test_audio_of_another_rate_is_refused(tiny, tmp_path):
    with pytest.raises(ValueError):
        main(["recognize", str(tiny.folder), write(tmp_path / "a.wav", np.zeros(800), rate=8000)])
