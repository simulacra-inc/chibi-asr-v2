import math

import torch

from chibi_asr_v2.zipformer import AttentionWeights, ChunkCausalConv, Downsample, Left, positions


def test_left_keeps_the_last_frames_whatever_the_chunks():
    x = torch.arange(20.0)[:, None]
    left = Left(5)
    seen = [left.join(x[a:b])[:, 0].tolist() for a, b in ((0, 3), (3, 4), (4, 12), (12, 20))]
    assert seen == [[*range(a, b)] for a, b in ((0, 3), (0, 4), (0, 12), (7, 20))]
    left = Left(3, torch.zeros(2, 3), dim=1)
    assert left.join(torch.ones(2, 1)).tolist() == [[0, 0, 0, 1]] * 2
    assert left.frames.tolist() == [[0, 0, 1]] * 2


def test_attention_scores_pair_every_target_with_its_source_and_their_offset(tiny):
    net = tiny.config.network
    stack = net.stacks[0]
    torch.manual_seed(0)
    attention = AttentionWeights(net, stack).requires_grad_(False)
    x, left = torch.randn(9, stack.dim), Left(4)
    attention(x[:6], positions(net.pos_dim, -5, 5, "cpu"), left)       # leaves frames 2..5
    got = attention(x[6:], positions(net.pos_dim, -6, 2, "cpu"), left)
    h, q, p = stack.heads, net.query_head_dim, net.pos_head_dim
    projected = attention.in_proj(x)
    for head in range(h):
        for i, target in enumerate(range(6, 9)):
            scores = []
            for source in range(2, 9):
                query = projected[target, head * q:(head + 1) * q]
                key = projected[source, (h + head) * q:(h + head + 1) * q]
                by_position = projected[target, 2 * h * q + head * p:2 * h * q + (head + 1) * p]
                offset = attention.linear_pos(positions(net.pos_dim, source - target, source - target, "cpu"))[0]
                scores.append(query @ key + by_position @ offset[head * p:(head + 1) * p])
            torch.testing.assert_close(got[head, i], torch.stack(scores).softmax(0))


def test_positions_are_the_compressed_offsets_harmonics():
    dim = 16
    got = positions(dim, -40, 3, "cpu")
    assert got.shape == (44, dim)
    for row, offset in ((0, -40), (39, -1), (40, 0), (43, 3)):
        squeezed = math.copysign(math.sqrt(dim) * math.log(abs(offset) / math.sqrt(dim) + 1), offset)
        angle = math.atan(squeezed * 2 * math.pi / dim)
        want = [f(angle * k) for k in range(1, dim // 2 + 1) for f in (math.cos, math.sin)]
        want[-1] = 1.0
        torch.testing.assert_close(got[row], torch.tensor(want), atol=1e-5, rtol=0)


def test_chunk_convolution_sees_the_past_through_one_kernel_and_the_chunk_through_the_other():
    torch.manual_seed(0)
    dim, kernel = 3, 7
    conv = ChunkCausalConv(dim, kernel).requires_grad_(False)
    conv.chunkwise_conv_scale.normal_()
    half = kernel // 2
    for sizes in ((4, 4), (10, 9)):           # chunks shorter and longer than the kernel
        x = torch.randn(sum(sizes), dim)
        left, start, got = Left(half, torch.zeros(half, dim)), 0, []
        for t in sizes:
            got.append(conv(x[start:start + t], left))
            start += t
        got, start = torch.cat(got), 0
        for t in sizes:
            for i in range(t):
                for c in range(dim):
                    want = conv.causal_conv.bias[c] + sum(
                        conv.causal_conv.weight[c, 0, half - j] * x[start + i - j, c]
                        for j in range(half + 1) if start + i - j >= 0)
                    within = conv.chunkwise_conv.bias[c] + sum(
                        conv.chunkwise_conv.weight[c, 0, half + j] * x[start + i + j, c]
                        for j in range(-half, half + 1) if 0 <= i + j < t)
                    scale = 1.0
                    if i < kernel:
                        scale += conv.chunkwise_conv_scale[0, c, i]
                    if t - 1 - i < kernel:
                        scale += conv.chunkwise_conv_scale[1, c, kernel - (t - i)]
                    torch.testing.assert_close(got[start + i, c], want + within * scale)
            start += t


def test_downsample_repeats_the_last_frame_to_fill_a_group():
    down = Downsample(4).requires_grad_(False)
    down.bias.copy_(torch.tensor([0.1, 0.2, 0.3, 0.4]).log())
    x = torch.tensor([1.0, 2, 3, 4, 10, 20])[:, None]
    torch.testing.assert_close(down(x)[:, 0], torch.tensor([3.0, 0.1 * 10 + 0.9 * 20]))
