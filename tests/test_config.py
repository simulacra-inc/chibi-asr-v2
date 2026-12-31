import copy
import json

import pytest
import torch

from chibi_asr_v2 import config as C


def test_checkpoint_round_trip(tiny, tmp_path):
    C.write(tmp_path, tiny.config, tiny.model.state_dict())
    config, state = C.read(tmp_path)
    assert config == tiny.config
    assert state.keys() == tiny.model.state_dict().keys()
    assert all(torch.equal(state[k], v) for k, v in tiny.model.state_dict().items())


def test_a_missing_or_unknown_key_at_any_depth_is_refused(tiny):
    good = json.loads((tiny.folder / "config.json").read_text())

    def places(d):
        yield d
        for key in ("audio", "network", "stream", "decoding"):
            yield d[key]
        yield d["network"]["stacks"][1]
        yield d["network"]["swoosh_l"]
        yield d["decoding"]["searches"][0]["blank_penalty"]

    for i in range(len(list(places(good)))):
        for change in (lambda p: p.pop(list(p)[-1]), lambda p: p.update(extra=1)):
            broken = copy.deepcopy(good)
            change(list(places(broken))[i])
            with pytest.raises(ValueError):
                C.from_dict(broken)
    with pytest.raises(ValueError):
        C.from_dict({**good, "format": C.FORMAT + 1})
    with pytest.raises(ValueError):
        C.from_dict({**good, "fillers": ["not a token"]})


def test_a_value_of_another_type_is_refused(tiny):
    good = json.loads((tiny.folder / "config.json").read_text())
    C.from_dict(good)
    for change in (lambda d: d.update(filler_before=list(d["filler_before"])), lambda d: d["decoding"].update(tail="43"),
                   lambda d: d["decoding"].update(beam=2.5), lambda d: d["network"].update(embed_channels=[8, "16"]),
                   lambda d: d["decoding"]["searches"][0].update(word_score="1")):
        broken = copy.deepcopy(good)
        change(broken)
        with pytest.raises(ValueError):
            C.from_dict(broken)
