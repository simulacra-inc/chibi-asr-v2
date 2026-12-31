import torch
import torch.nn.functional as F


def test_embedding_in_chunks_equals_the_whole_but_where_the_whole_sees_no_frames_ahead(tiny):
    embed = tiny.model.encoder_embed
    feats = torch.randn(32 * 4 + embed.ahead, 80, generator=torch.Generator().manual_seed(0))
    whole = embed(feats, embed.start(), ends=True)
    left = embed.start()
    chunks = torch.cat([embed(feats[i:i + 32 + embed.ahead], left, ends=False) for i in range(0, 128, 32)])
    assert len(whole) == (len(feats) - 7) // 2 and len(chunks) == 64
    torch.testing.assert_close(chunks, whole[:64], atol=1e-5, rtol=1e-5)


def test_the_predictor_reads_minus_one_as_no_token(tiny):
    p = tiny.model.decoder
    x = torch.stack([torch.zeros(16), p.embedding.weight[3]], 1)[None]
    torch.testing.assert_close(tiny.predict([[-1, 3]]), F.relu(p.conv(x))[..., 0])
