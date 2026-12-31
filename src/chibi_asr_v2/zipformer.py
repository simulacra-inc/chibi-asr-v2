"""The Zipformer2 encoder for inference, one utterance at a time: (frames, channels) tensors without a batch.

Rewritten from icefall's zipformer.py and scaling.py (https://github.com/k2-fsa/icefall at bd32d395, Copyright 2022-2023
Xiaomi Corp., authors Daniel Povey and Zengwei Yao, Apache-2.0), with its parameter names and without what only
training uses. Reading a whole utterance is reading it as one chunk with nothing to its left, so both modes run the
same code; what a chunk sees of the past is in the Left objects of the state it is given.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


class Left:
    """The last `keep` frames of one module's input, which its next chunk sees to its left. icefall holds a fixed
    number of frames and masks those before the audio's start in attention; here attention starts with none, which
    gives the same weights."""

    def __init__(self, keep, frames=None, dim=0):
        self.keep, self.frames, self.dim = keep, frames, dim

    def __len__(self):
        return 0 if self.frames is None else self.frames.shape[self.dim]

    def join(self, x):
        """`x` after the kept frames; the last of the result are kept for the next chunk."""
        joined = x if self.frames is None else torch.cat([self.frames, x], self.dim)
        keep = min(self.keep, joined.shape[self.dim])
        self.frames = joined.narrow(self.dim, joined.shape[self.dim] - keep, keep)
        return joined


@dataclass
class LayerState:
    key: Left
    nonlin: Left
    value1: Left
    value2: Left
    conv1: Left
    conv2: Left


class Swoosh(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c

    def forward(self, x):
        return F.softplus(x - self.c.shift) - self.c.slope * x - self.c.offset


class BiasNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.log_scale = nn.Parameter(torch.tensor(1.0))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        return x * (((x - self.bias) ** 2).mean(-1, keepdim=True) ** -0.5 * self.log_scale.exp())


class Bypass(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.bypass_scale = nn.Parameter(torch.full((dim,), 0.5))

    def forward(self, before, after):
        return before + (after - before) * self.bypass_scale


def positions(dim, first, last, device):
    """CompactRelPositionalEncoding of the offsets first..last -> (last - first + 1, dim)."""
    x = torch.arange(first, last + 1, device=device, dtype=torch.float32)[:, None]
    squeeze = dim ** 0.5
    x = squeeze * x.sign() * ((x.abs() + squeeze).log() - math.log(squeeze))
    angle = (x / (dim / (2 * math.pi))).atan() * torch.arange(1, dim // 2 + 1, device=device)
    out = torch.stack([angle.cos(), angle.sin()], -1).flatten(1)
    out[:, -1] = 1.0         # a bias takes the last sine's place
    return out


class AttentionWeights(nn.Module):
    def __init__(self, net, stack):
        super().__init__()
        self.heads = stack.heads
        self.sizes = [stack.heads * d for d in (net.query_head_dim, net.query_head_dim, net.pos_head_dim)]
        self.in_proj = nn.Linear(stack.dim, sum(self.sizes))
        self.linear_pos = nn.Linear(net.pos_dim, stack.heads * net.pos_head_dim, bias=False)

    def split_heads(self, x):
        return x.reshape(len(x), self.heads, -1).transpose(0, 1)

    def forward(self, x, offsets, left, valid=None):
        """(T, dim) -> (heads, T, S) weights over the S frames of the left context and x. `offsets` encodes source
        minus target from -(S - 1) to T - 1. Frames of x from `valid` on are given no weight."""
        query, key, by_position = self.in_proj(x).split(self.sizes, -1)
        key = left.join(key)
        t, s = len(x), len(key)
        scores = self.split_heads(query) @ self.split_heads(key).mT
        by_offset = self.split_heads(by_position) @ self.split_heads(self.linear_pos(offsets)).mT
        column = torch.arange(s, device=x.device) + torch.arange(t - 1, -1, -1, device=x.device)[:, None]
        scores = scores + by_offset.gather(2, column.expand(self.heads, t, s))
        if valid is not None:
            scores[..., s - t + valid:] = float("-inf")
        return scores.softmax(-1)


class SelfAttention(nn.Module):
    def __init__(self, net, stack):
        super().__init__()
        hidden = stack.heads * net.value_head_dim
        self.in_proj = nn.Linear(stack.dim, hidden)
        self.out_proj = nn.Linear(hidden, stack.dim)

    def forward(self, x, weights, left):
        value = left.join(self.in_proj(x))
        value = value.reshape(len(value), len(weights), -1).transpose(0, 1)
        return self.out_proj((weights @ value).transpose(0, 1).flatten(1))


class NonlinAttention(nn.Module):
    def __init__(self, stack):
        super().__init__()
        self.in_proj = nn.Linear(stack.dim, 3 * stack.nonlin_attention)
        self.out_proj = nn.Linear(stack.nonlin_attention, stack.dim)

    def forward(self, x, weights, left):
        """`weights` (T, S) are the first head's."""
        gate, x, out = self.in_proj(x).chunk(3, -1)
        return self.out_proj(weights @ left.join(x * gate.tanh()) * out)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden, swoosh_l):
        super().__init__()
        self.in_proj = nn.Linear(dim, hidden)
        self.activation = swoosh_l
        self.out_proj = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.out_proj(self.activation(self.in_proj(x)))


class ChunkCausalConv(nn.Module):
    """A causal depthwise convolution plus one that sees only the chunk, scaled near the chunk's edges."""

    def __init__(self, dim, kernel):
        super().__init__()
        self.kernel = kernel
        self.causal_conv = nn.Conv1d(dim, dim, kernel // 2 + 1, groups=dim)
        self.chunkwise_conv = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.chunkwise_conv_scale = nn.Parameter(torch.zeros(2, dim, kernel))

    def edge_scale(self, t):
        n = min(t, self.kernel)
        first, last = self.chunkwise_conv_scale
        return 1 + F.pad(first[:, :n], (0, t - n)) + F.pad(last[:, -n:], (t - n, 0))

    def forward(self, x, left):
        t = len(x)
        x = left.join(x).T
        return (self.causal_conv(x) + self.chunkwise_conv(x[:, -t:]) * self.edge_scale(t)).T


class ConvModule(nn.Module):
    def __init__(self, dim, kernel, swoosh_r):
        super().__init__()
        self.in_proj = nn.Linear(dim, 2 * dim)
        self.depthwise_conv = ChunkCausalConv(dim, kernel)
        self.activation = swoosh_r
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x, left, valid=None):
        """Frames from `valid` on are zeros to the convolution, which still sees the end of x as its chunk's end."""
        x, gate = self.in_proj(x).chunk(2, -1)
        x = x * gate.sigmoid()
        if valid is not None:
            x[valid:] = 0
        return self.out_proj(self.activation(self.depthwise_conv(x, left)))


class Layer(nn.Module):
    def __init__(self, net, stack):
        super().__init__()
        dim, swoosh_l, swoosh_r = stack.dim, Swoosh(net.swoosh_l), Swoosh(net.swoosh_r)
        self.stack = stack
        self.self_attn_weights = AttentionWeights(net, stack)
        self.self_attn1 = SelfAttention(net, stack)
        self.self_attn2 = SelfAttention(net, stack)
        self.feed_forward1, self.feed_forward2, self.feed_forward3 = (
            FeedForward(dim, hidden, swoosh_l) for hidden in stack.feedforward)
        self.nonlin_attention = NonlinAttention(stack)
        self.conv_module1 = ConvModule(dim, stack.kernel, swoosh_r)
        self.conv_module2 = ConvModule(dim, stack.kernel, swoosh_r)
        self.norm = BiasNorm(dim)
        self.bypass = Bypass(dim)
        self.bypass_mid = Bypass(dim)

    def start(self, left):
        """The state before any audio; attention will see `left` past frames."""
        before = self.stack.kernel // 2
        silence = self.norm.bias.new_zeros(before, self.stack.dim)
        return LayerState(key=Left(left), nonlin=Left(left), value1=Left(left), value2=Left(left),
                          conv1=Left(before, silence), conv2=Left(before, silence))

    def forward(self, x, offsets, state, valid=None):
        before = x
        weights = self.self_attn_weights(x, offsets, state.key, valid)
        x = x + self.feed_forward1(x)
        x = x + self.nonlin_attention(x, weights[0], state.nonlin)
        x = x + self.self_attn1(x, weights, state.value1)
        x = x + self.conv_module1(x, state.conv1, valid)
        x = x + self.feed_forward2(x)
        x = self.bypass_mid(before, x)
        x = x + self.self_attn2(x, weights, state.value2)
        x = x + self.conv_module2(x, state.conv2, valid)
        x = x + self.feed_forward3(x)
        return self.bypass(before, self.norm(x))


class Layers(nn.Module):
    def __init__(self, net, stack):
        super().__init__()
        self.pos_dim = net.pos_dim
        self.layers = nn.ModuleList(Layer(net, stack) for _ in range(stack.layers))

    def start(self, left):
        return [layer.start(left) for layer in self.layers]

    def forward(self, x, states, valid=None):
        """`valid` frames of x are the audio's, and the others follow it as padding: attention and the convolution
        modules leave them out, while they are computed like the rest. None is all of them."""
        offsets = positions(self.pos_dim, -(len(states[0].key) + len(x) - 1), len(x) - 1, x.device)
        for layer, state in zip(self.layers, states, strict=True):
            x = layer(x, offsets, state, valid)
        return x


class Downsample(nn.Module):
    """A weighted mean of every `factor` frames; the last frame is repeated to fill the last group."""

    def __init__(self, factor):
        super().__init__()
        self.factor = factor
        self.bias = nn.Parameter(torch.zeros(factor))

    def forward(self, x):
        x = torch.cat([x, x[-1:].expand(-len(x) % self.factor, -1)])
        return (x.unflatten(0, (-1, self.factor)) * self.bias.softmax(0)[:, None]).sum(1)


class DownsampledLayers(nn.Module):
    def __init__(self, net, stack):
        super().__init__()
        self.factor = stack.downsample
        self.downsample = Downsample(stack.downsample)
        self.encoder = Layers(net, stack)
        self.out_combiner = Bypass(stack.dim)

    def start(self, left):
        return self.encoder.start(left // self.factor)

    def forward(self, x, states, valid=None):
        """A group is the audio's when its first frame is, so one at the audio's end also mixes in padding."""
        y = self.encoder(self.downsample(x), states, None if valid is None else -(-valid // self.factor))
        return self.out_combiner(x, y.repeat_interleave(self.factor, 0)[:len(x)])


class Zipformer(nn.Module):
    def __init__(self, net):
        super().__init__()
        if net.stacks[-1].dim != max(s.dim for s in net.stacks):
            raise ValueError("The last stack must be the widest: its output is the encoder's")
        self.dims = [s.dim for s in net.stacks]
        # A stack at the full rate has no downsampling around it, which its parameters' names show.
        self.encoders = nn.ModuleList((Layers if s.downsample == 1 else DownsampledLayers)(net, s)
                                      for s in net.stacks)
        self.downsample_output = Downsample(net.output_downsample)

    def start(self, left):
        return [encoder.start(left) for encoder in self.encoders]

    def forward(self, x, states, valid=None):
        """(T, dim) at 50 Hz -> (every stack's output at 50 Hz, the encoder's output at 25 Hz); `valid` as in
        Layers.forward."""
        outputs = []
        for dim, encoder, state in zip(self.dims, self.encoders, states, strict=True):
            x = encoder(F.pad(x, (0, dim - x.shape[-1])), state, valid)     # adds zero channels, or drops the last
            outputs.append(x)
        return outputs, self.downsample_output(x)
