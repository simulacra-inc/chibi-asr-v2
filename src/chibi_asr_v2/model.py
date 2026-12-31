"""The network around the encoder: the convolutions before it, the stateless predictor and the joiner.

Rewritten for inference from icefall's subsampling.py, decoder.py and joiner.py (https://github.com/k2-fsa/icefall at
bd32d395, Copyright 2021-2023 Xiaomi Corp., Apache-2.0). Parameters keep the names of the trained model, whose icefall
modules are `encoder_embed`, `encoder`, `decoder` (the predictor) and `joiner`; `frontend` is the log-mel's
normalisation.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .audio import Frontend
from .zipformer import BiasNorm, Left, Swoosh, Zipformer


@dataclass
class State:
    """What the encoder keeps between chunks."""
    convnext: Left
    stacks: list             # of each stack, the zipformer.LayerState of each layer


@dataclass
class Encoded:
    """One pass of the encoder: a chunk, or the whole utterance."""
    embed: torch.Tensor      # the convolutions' output, 50 Hz
    stacks: list             # each stack's output, 50 Hz
    out: torch.Tensor        # the encoder's output, 25 Hz


class ConvNeXt(nn.Module):
    def __init__(self, channels, net):
        super().__init__()
        self.ahead = net.convnext_kernel // 2
        self.depthwise_conv = nn.Conv2d(channels, channels, net.convnext_kernel, padding=(0, self.ahead),
                                        groups=channels)
        self.pointwise_conv1 = nn.Conv2d(channels, net.convnext_hidden, 1)
        self.activation = Swoosh(net.swoosh_l)
        self.pointwise_conv2 = nn.Conv2d(net.convnext_hidden, channels, 1)

    def forward(self, x, left):
        """(channels, T + ahead, bands) -> (channels, T, bands)"""
        x, ahead = x[:, :-self.ahead], x[:, -self.ahead:]
        y = self.depthwise_conv(torch.cat([left.join(x), ahead], 1))
        return x + self.pointwise_conv2(self.activation(self.pointwise_conv1(y)))


class Embed(nn.Module):
    """Log-mel at 100 Hz -> (frames, dim) at 50 Hz. T log-mel frames give (T - 7) // 2, less the ConvNeXt's frames
    ahead unless the audio ends here."""

    def __init__(self, n_mels, net):
        super().__init__()
        a, b, c = net.embed_channels
        # The keys are the convolutions' places in icefall's Sequential.
        self.conv = nn.ModuleDict({"0": nn.Conv2d(1, a, 3, padding=(0, 1)), "4": nn.Conv2d(a, b, 3, stride=2),
                                   "7": nn.Conv2d(b, c, 3, stride=(1, 2))})
        self.activation = Swoosh(net.swoosh_r)
        self.convnext = ConvNeXt(c, net)
        self.bands = ((n_mels - 1) // 2 - 1) // 2
        self.channels = c
        self.out = nn.Linear(c * self.bands, net.stacks[0].dim)
        self.out_norm = BiasNorm(net.stacks[0].dim)

    @property
    def ahead(self):
        """Log-mel frames read past the 2 T that T output frames advance by."""
        return 7 + 2 * self.convnext.ahead

    def start(self):
        ahead = self.convnext.ahead
        return Left(ahead, self.out.weight.new_zeros(self.channels, ahead, self.bands), dim=1)

    def forward(self, x, left, ends):
        x = x[None]
        for conv in self.conv.values():
            x = self.activation(conv(x))
        if ends:
            x = F.pad(x, (0, 0, 0, self.convnext.ahead))
        x = self.convnext(x, left)
        return self.out_norm(self.out(x.transpose(0, 1).flatten(1)))


class Predictor(nn.Module):
    def __init__(self, vocab, net):
        super().__init__()
        d = net.predictor_dim
        self.context = net.predictor_context
        self.embedding = nn.Embedding(vocab, d)
        self.conv = nn.Conv1d(d, d, net.predictor_context, groups=d // net.predictor_group, bias=False)

    def forward(self, history):
        """(N, context) last tokens, -1 where there is none yet -> (N, dim)"""
        x = self.embedding(history.clamp(min=0)) * (history >= 0)[..., None]
        return F.relu(self.conv(x.mT))[..., 0]


class Joiner(nn.Module):
    def __init__(self, vocab, net):
        super().__init__()
        self.encoder_proj = nn.Linear(net.stacks[-1].dim, net.joiner_dim)
        self.decoder_proj = nn.Linear(net.predictor_dim, net.joiner_dim)
        self.output_linear = nn.Linear(net.joiner_dim, vocab)

    def forward(self, encoded, predicted):
        """Projected encoder frames and predictor outputs -> logits over the vocabulary."""
        return self.output_linear(torch.tanh(encoded + predicted))


class Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        net, vocab = config.network, len(config.tokens)
        self.frontend = Frontend(config.audio)
        self.encoder_embed = Embed(config.audio.n_mels, net)
        self.encoder = Zipformer(net)
        self.decoder = Predictor(vocab, net)
        self.joiner = Joiner(vocab, net)
        self.requires_grad_(False)

    def start(self, left):
        """The state before any audio, for chunks whose attention sees `left` past 50 Hz frames."""
        return State(self.encoder_embed.start(), self.encoder.start(left))

    def encode(self, feats, state, ends=False, padding=0):
        """The next (T, n_mels) of log-mel, `ahead` frames past the chunk included -> Encoded, moving `state` on.
        With `ends` nothing follows them, and zeros take the place of the frames ahead. The last `padding` frames are
        read as a batch's padding (zipformer.Layers.forward) and left out of the Encoded."""
        x = self.encoder_embed(feats, state.convnext, ends)
        if not padding:
            return Encoded(x, *self.encoder(x, state.stacks))
        if not ends:
            raise ValueError("Only a whole utterance is read with padding")
        valid = (len(feats) - padding - 7) // 2
        stacks, out = self.encoder(x, state.stacks, valid)
        return Encoded(x[:valid], [s[:valid] for s in stacks], out[:-(-valid // self.encoder.downsample_output.factor)])
