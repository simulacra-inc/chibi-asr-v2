from types import SimpleNamespace

import torch

from chibi_asr_v2.search import Beam, Greedy
from chibi_asr_v2.words import Dictionary

TOKENS = ["<blank>", "<unk>", " ", "x", "y", "z", "A", "！"]


def table_model(table):
    """A transducer whose logits are table[frame id, last token]; an encoder frame is its id."""
    def joiner(frame, predicted):
        return table[int(frame[0]), predicted[:, 0].long()].clone()
    joiner.encoder_proj = joiner.decoder_proj = lambda x: x
    joiner.output_linear = SimpleNamespace(weight=table)
    decoder = lambda history: history[:, -1:].float()
    decoder.context = 2
    return SimpleNamespace(joiner=joiner, decoder=decoder)


def frames(n):
    return torch.arange(float(n))[:, None]


def run(search, n):
    search.advance(frames(n))
    return search.tokens


def random_table(seed, n, vocab):
    table = torch.randn(n, vocab, vocab, generator=torch.Generator().manual_seed(seed)) * 2
    table[:, :, 0] += 1.5
    return table


def test_a_beam_of_one_is_greedy_search():
    model = table_model(random_table(0, 40, 7))
    for penalty in (0.0, 1.0):
        want = run(Greedy(model, penalty), 40)
        assert want and run(Beam(model, 1, penalty), 40) == want


def test_the_blank_penalty_writes_more():
    model = table_model(random_table(0, 40, 7))
    for search in (Greedy, lambda *a: Beam(model, 4, a[1])):
        lengths = [len(run(search(model, p), 40)) for p in (-20.0, 0.0, 20.0)]
        assert lengths[0] == 0 < lengths[1] < lengths[2] == 40


def test_advancing_in_pieces_is_one_search():
    model = table_model(random_table(1, 40, len(TOKENS)))
    whole = run(Beam(model, 4, 0.5, Dictionary(["xy", "zA"], TOKENS, 1.0)), 40)
    pieces = Beam(model, 4, 0.5, Dictionary(["xy", "zA"], TOKENS, 1.0))
    for a, b in ((0, 1), (1, 9), (9, 40)):
        pieces.advance(frames(40)[a:b])
    assert whole and pieces.tokens == whole


def test_beam_keeps_a_token_that_greedy_drops_for_a_worse_next_frame():
    table = torch.zeros(2, 3, 3)
    table[0, 0] = torch.tensor([-10.0, 0.1, 0.0])       # 1 slightly before 2
    table[1, 1] = torch.tensor([0.01, 0.0, 0.0])        # after 1, the next frame is unsure
    table[1, 2] = torch.tensor([5.0, 0.0, 0.0])         # after 2, it is sure of the blank
    model = table_model(table)
    assert run(Greedy(model, 0.0), 2) == [1]
    assert run(Beam(model, 2, 0.0), 2) == [2]


def test_beam_adds_the_probabilities_of_paths_with_the_same_tokens():
    table = torch.full((2, 3, 3), -20.0)
    table[0, 0] = torch.tensor([0.3, 0.3, 0.4]).log()    # [1] by two paths of 0.3, [2] by one of 0.4
    table[1, 0, 1] = table[1, 1, 0] = table[1, 2, 0] = 0.0
    assert run(Beam(table_model(table), 3, 0.0), 2) == [1]


def test_a_registered_word_wins_and_an_unfinished_one_gives_its_bonus_back():
    v = len(TOKENS)
    table = torch.full((2, v, v), -10.0)
    table[0, 0, 3], table[0, 0, 4] = 0.1, 0.0            # x slightly before y
    table[1, 3, 0] = table[1, 4, 0] = 5.0                # then the blank, whichever came
    model = table_model(table)
    decode = lambda words: run(Beam(model, 4, 0.0, Dictionary(words, TOKENS, 1.0)), 2)
    assert run(Beam(model, 4, 0.0), 2) == decode([]) == [3]
    assert decode(["y"]) == [4]
    assert decode(["yx"]) == [3]


def test_a_words_first_token_is_kept_by_its_bonus():
    v = len(TOKENS)
    table = torch.full((2, v, v), -10.0)
    table[0, 0, 3:6] = torch.tensor([0.2, 0.1, 0.0])     # z is third, outside a beam of two without its bonus
    table[1, 3:5, 0] = 1.0
    table[1, 5, 6] = 5.0
    model = table_model(table)
    assert run(Beam(model, 2, 0.0, Dictionary(["zA"], TOKENS, 1.0)), 2) == [5, 6]
