import itertools

import pytest

from chibi_asr_v2.words import Dictionary, token_ids

TOKENS = ["<blank>", "<unk>", " ", "x", "y", "z", "A", "！"]


def test_a_hypothesis_ends_with_the_bonus_of_every_word_in_it_and_nothing_for_unfinished_ones():
    words, score = ["xy", "xyz", "yz", "zx", "y", "xxy", "xy"], 1.5
    d = Dictionary(words, TOKENS, score)
    for length in range(7):
        for text in map("".join, itertools.product("xyz", repeat=length)):
            state, total = 0, 0.0
            for token in token_ids(text, TOKENS) if text else []:
                total += float(d.bonuses([state], "cpu")[0, token])
                state = d.step(state, token)
            found = sum(score * len(w) for w in set(words) for i in range(length) if text.startswith(w, i))
            assert total + d.final(state) == pytest.approx(found)


def test_the_blank_neither_scores_nor_leaves_a_word():
    d = Dictionary(["xyz"], TOKENS, 1.0)
    state = d.step(d.step(0, 3), 4)
    assert d.step(state, 0) == state
    assert d.bonuses([state], "cpu")[0].tolist() == [0, -2, -2, -1, -2, 4, -2, -2]     # x starts again; z is held 1 and given 3


def test_words_take_the_vocabularys_forms():
    assert token_ids("Ａ！ x", TOKENS) == [6, 7, 2, 3]
    for word in ("xq", ""):
        with pytest.raises(ValueError):
            token_ids(word, TOKENS)
