"""A checkpoint: a folder with `config.json` (every constant the computation uses) and `model.safetensors` (float32,
under the names model.py gives). Reading refuses a missing or unknown key; nothing is filled in from a default."""
import dataclasses
import json
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Union, get_args, get_origin, get_type_hints

from safetensors.torch import load_file, save_file

FORMAT = 1
MODEL = "chibi-asr-v2"


@dataclass(frozen=True)
class Audio:
    sample_rate: int
    n_fft: int
    hop: int
    window: int              # samples of a periodic Hann window
    n_mels: int
    f_min: float
    f_max: float
    log_floor: float


@dataclass(frozen=True)
class Swoosh:
    """log(1 + exp(x - shift)) - slope * x - offset"""
    shift: float
    slope: float
    offset: float


@dataclass(frozen=True)
class Stack:
    dim: int
    downsample: int          # of the 50 Hz frames the convolutions give
    layers: int
    heads: int
    feedforward: list[int]   # hidden sizes of a layer's three feed-forward modules
    nonlin_attention: int    # hidden size
    kernel: int              # of the two convolution modules


@dataclass(frozen=True)
class Network:
    embed_channels: list[int]
    convnext_hidden: int
    convnext_kernel: int
    stacks: list[Stack]
    query_head_dim: int
    value_head_dim: int
    pos_head_dim: int
    pos_dim: int
    output_downsample: int
    predictor_dim: int
    predictor_context: int   # tokens the predictor sees
    predictor_group: int     # channels per group of its convolution
    joiner_dim: int
    swoosh_l: Swoosh
    swoosh_r: Swoosh


@dataclass(frozen=True)
class Streaming:
    chunk: int               # 50 Hz frames read at a time
    left: int                # 50 Hz frames of the past that attention sees


@dataclass(frozen=True)
class Penalty:
    stream: float
    full: float


@dataclass(frozen=True)
class Search:
    """What the development sets chose for one beam width; `beam` 1 is greedy search."""
    beam: int
    blank_penalty: Penalty
    word_score: float | None     # None where no score was chosen


@dataclass(frozen=True)
class Decoding:
    tail: int                # log-mel frames of silence read after the audio
    padding: int             # log-mel frames of silence after a whole utterance's tail, read as a batch's padding
    beam: int                # the width used when none is asked for
    searches: list[Search]
    write_fillers: bool


@dataclass(frozen=True)
class Config:
    format: int
    model: str
    name: str
    version: str
    license: str
    source: dict
    data: list
    audio: Audio
    network: Network
    stream: Streaming
    decoding: Decoding
    fillers: list            # the tokens that write a filler
    filler_before: str       # left out, a filler spelled in characters goes only at the start, after one of these
                             # characters or after a dropped filler token
    tokens: list             # what each token id writes; 0 is the blank


def _fits(value, kind):
    """Whether a value of config.json has its field's type; a wrong one would fail only where the value is used."""
    if kind is type(None):
        return value is None
    if get_origin(kind) in (Union, types.UnionType):
        return any(_fits(value, k) for k in get_args(kind))
    if get_origin(kind) is list:
        return isinstance(value, list) and all(_fits(v, get_args(kind)[0]) for v in value)
    if kind in (int, float):
        return isinstance(value, (int, float) if kind is float else int) and not isinstance(value, bool)
    return isinstance(value, kind)


def _parse(cls, d, where):
    kinds = get_type_hints(cls)
    if set(d) != set(kinds):
        raise ValueError(f"{where}: missing {sorted(set(kinds) - set(d))}, unknown {sorted(set(d) - set(kinds))}")
    out = {}
    for name, kind in kinds.items():
        inner = get_args(kind)
        if dataclasses.is_dataclass(kind):
            out[name] = _parse(kind, d[name], f"{where} {name}")
        elif inner and dataclasses.is_dataclass(inner[0]):
            out[name] = [_parse(inner[0], x, f"{where} {name}[{i}]") for i, x in enumerate(d[name])]
        elif _fits(d[name], kind):
            out[name] = d[name]
        else:
            raise ValueError(f"{where}: {name} is {d[name]!r}, not {kind}")
    return cls(**out)


def from_dict(d):
    if d.get("format") != FORMAT or d.get("model") != MODEL:
        raise ValueError(f"config.json is {d.get('model')} format {d.get('format')}; "
                         f"this package reads {MODEL} format {FORMAT}")
    config = _parse(Config, d, "config.json")
    if not set(config.fillers) <= set(config.tokens):
        raise ValueError(f"config.json: fillers {sorted(set(config.fillers) - set(config.tokens))} are not tokens")
    return config


def read(folder):
    """Checkpoint folder -> (Config, state dict of float32 tensors)."""
    folder = Path(folder)
    return (from_dict(json.loads((folder / "config.json").read_text(encoding="utf-8"))),
            load_file(folder / "model.safetensors"))


def write(folder, config, state):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().float().cpu().contiguous() for k, v in state.items()}
    save_file(state, folder / "model.safetensors", metadata={"format": str(config.format)})
    (folder / "config.json").write_text(json.dumps(dataclasses.asdict(config), ensure_ascii=False, indent=1) + "\n",
                                        encoding="utf-8")
