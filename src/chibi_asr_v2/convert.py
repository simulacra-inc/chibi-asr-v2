"""The trained checkpoint of the private lab -> the released folder.

The lab's file is a torch checkpoint: `model`, the weights under icefall's names, `frontend`, the log-mel's
normalisation, and `model_config`. The weights keep their names. Left out are those inference never uses: the CTC head
and the simple joiner of the pruned RNN-T loss (UNUSED), which only training computes, and each layer's own
`bypass_scale`, which icefall keeps from an earlier design and computes nothing with.
"""
import hashlib
import json
import re
import subprocess
import tomllib
from pathlib import Path

import torch

from . import config as C
from .model import Model

REPOSITORY = "https://github.com/simulacra-inc/chibi-asr-v2"
ROOT = Path(__file__).resolve().parents[2]
UNUSED = re.compile(r"(simple_am_proj|simple_lm_proj|ctc_output)\."
                    r"|encoder\.encoders\.\d+\.(encoder\.)?layers\.\d+\.bypass_scale$")

DATA = [
    {"name": "ReazonSpeech v2", "source": "https://huggingface.co/datasets/reazon-research/reazonspeech",
     "license": "used under Article 30-4 of the Japanese Copyright Act; not redistributed", "use": "training audio"},
    {"name": "YODAS 3.1, Japanese", "source": "https://huggingface.co/datasets/espnet/yodas3.1",
     "license": "CC BY 4.0", "use": "training audio"},
    {"name": "Haas-ja-v1.5", "source": "https://huggingface.co/third-intelligence/Haas-ja-v1.5",
     "license": "Apache-2.0", "use": "its transcripts of the training audio are the training labels"},
    {"name": "MUSAN, noise and music", "source": "https://www.openslr.org/17/", "license": "CC BY 4.0",
     "use": "mixed into the training audio"},
    {"name": "Simulated room impulse responses", "source": "https://www.openslr.org/28/", "license": "Apache-2.0",
     "use": "applied to the training audio"},
]
FILLERS = ["えー、", "あの、", "あのー、", "えっと、", "えーと、", "ええと、"]     # the last ids, in this order
# The labels gave a filler its token only where the transcript without fillers was the verbatim one with them taken
# out, so the model also spells fillers in characters, mostly while streaming (seen 2026-12-31 on synthesized speech).
# Only where a token could stand is a spelled one left out: あの before a noun, or ええ for yes, stays.
FILLER_BEFORE = "、。？！"

AUDIO = C.Audio(sample_rate=16000, n_fft=512, hop=160, window=400, n_mels=80, f_min=20.0, f_max=8000.0,
                log_floor=1e-6)
STREAM = C.Streaming(chunk=16, left=128)
# Chosen on the development sets, parts of Common Voice 17's dev and Lux: the word score by the CER with the spoken
# words registered and with only others registered (2026-12-31, on 0.1.0's weights), and for each width the penalties
# with the lowest CER on the clean sets (2027-01-02), but streaming. There the lowest CER's penalty, 1.0 for greedy
# search and for beam 8, left many short words empty: of 200 synthesized words and 273 short recorded ones, greedy
# search left 42 and 22 empty at 1.0 and 18 and 6 at 2.0, for 0.16 points of CER, and beam 8 25 and 6 at 1.0 and 10
# and 2 at 1.5, for 0.08 points.
# The model was trained in batches sorted by length, where all but the longest utterance end in padding, and one
# utterance alone with full context was 0.2 to 0.5 points of CER worse than in such batches (Common Voice, beam 8:
# 0.1430 alone, 0.1405 batched). 4 to 128 frames of padding all gave the batches' CER (0.1401 with 8); 8 is the fewest
# that take the ConvNeXt's 3 frames of zeros past the audio.
DECODING = C.Decoding(tail=43, padding=8, beam=8, write_fillers=True, searches=[
    C.Search(beam=1, blank_penalty=C.Penalty(stream=2.0, full=0.5), word_score=None),
    C.Search(beam=4, blank_penalty=C.Penalty(stream=1.5, full=1.0), word_score=1.0),
    C.Search(beam=8, blank_penalty=C.Penalty(stream=1.5, full=1.0), word_score=1.5),
])


def network(mc):
    """The lab's model_config, with the sizes icefall derives from it or fixes written out."""
    if mc["tie"] or not mc["causal"]:
        raise ValueError("Only a causal model with untied vocabulary matrices is converted")
    stacks = [C.Stack(dim=dim, downsample=downsample, layers=layers, heads=heads,
                      feedforward=[ff * 3 // 4, ff, ff * 5 // 4], nonlin_attention=dim * 3 // 4, kernel=kernel)
              for dim, downsample, layers, heads, ff, kernel in zip(
                  mc["encoder_dim"], mc["downsampling_factor"], mc["num_encoder_layers"], mc["num_heads"],
                  mc["feedforward_dim"], mc["cnn_module_kernel"], strict=True)]
    return C.Network(
        embed_channels=[8, 32, 128], convnext_hidden=384, convnext_kernel=7, stacks=stacks,
        query_head_dim=mc["query_head_dim"], value_head_dim=mc["value_head_dim"], pos_head_dim=mc["pos_head_dim"],
        pos_dim=mc["pos_dim"], output_downsample=2, predictor_dim=mc["decoder_dim"],
        predictor_context=mc["context_size"], predictor_group=4, joiner_dim=mc["joiner_dim"],
        swoosh_l=C.Swoosh(shift=4.0, slope=0.08, offset=0.035),
        swoosh_r=C.Swoosh(shift=1.0, slope=0.08, offset=0.313261687))


def source(checkpoint):
    """This repository, the commit the code is at (+dirty when the package differs from it) and the lab's file."""
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=True).stdout
    dirty = git("status", "--porcelain", "--", "src", "pyproject.toml").strip()
    commit = git("rev-parse", "HEAD").strip() + ("+dirty" if dirty else "")
    return {"repository": REPOSITORY, "commit": commit,
            "converted_from": "sha256:" + hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()}


def convert(checkpoint, vocabulary, folder):
    """`checkpoint` and `vocabulary`, the JSON list of its tokens before the fillers, -> the released `folder`."""
    lab = torch.load(checkpoint, map_location="cpu", weights_only=True)
    tokens = json.loads(Path(vocabulary).read_text(encoding="utf-8")) + FILLERS
    if len(tokens) != lab["model_config"]["vocab_size"]:
        raise ValueError(f"{vocabulary} and the fillers are {len(tokens)} tokens; "
                         f"the model has {lab['model_config']['vocab_size']}")
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    config = C.Config(format=C.FORMAT, model=C.MODEL, name="chibi-asr-v2", version=version, license="Apache-2.0",
                      source=source(checkpoint), data=DATA, audio=AUDIO, network=network(lab["model_config"]),
                      stream=STREAM, decoding=DECODING, fillers=FILLERS, filler_before=FILLER_BEFORE,
                      tokens=tokens)
    state = {k: v for k, v in lab["model"].items() if not UNUSED.match(k)}
    state |= {f"frontend.{k}": v for k, v in lab["frontend"].items()}
    Model(config).load_state_dict(state)       # refuses a missing, unknown or misshapen tensor
    C.write(folder, config, state)
