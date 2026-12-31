"""The user dictionary: beam search adds `score` to a hypothesis for every token by which it follows a registered word,
and takes it back when the hypothesis leaves the word unfinished.

The states and scores are those of icefall's ContextGraph (https://github.com/k2-fsa/icefall at bd32d395, Copyright 2023
Xiaomi Corp., author Wei Kang, Apache-2.0), an Aho-Corasick automaton. icefall adds a token's bonus after choosing the
beam's candidates, so a word's first token has to reach the beam on its sound alone; search.Beam adds the bonuses to
every candidate before the choice.
"""
import unicodedata
from collections import deque

import torch


def token_ids(word, tokens):
    """The ids of `word`'s characters, each as the vocabulary writes it or else in its NFKC form (the vocabulary
    writes Latin letters and digits half-width but keeps full-width ！ and ？)."""
    index = {t: i for i, t in enumerate(tokens)}
    out = []
    for c in word:
        for d in (c if c in index else unicodedata.normalize("NFKC", c)):
            if d not in index:
                raise ValueError(f"{word!r} has {d!r}, which the vocabulary cannot write")
            out.append(index[d])
    if not out:
        raise ValueError("An empty word cannot be registered")
    return out


class Dictionary:
    """States are numbered, 0 being the root. `held[s]` is the bonus a hypothesis has only while it is in s, and
    `finished[s]` what it gets for good on reaching s: the bonuses of all words that end there."""

    def __init__(self, words, tokens, score):
        self.vocab = len(tokens)
        self.next, self.held, self.finished = [{}], [0.0], [0.0]
        for word in words:
            state = 0
            for token in token_ids(word, tokens):
                if token not in self.next[state]:
                    self.next[state][token] = len(self.next)
                    self.next.append({})
                    self.held.append(self.held[state] + score)
                    self.finished.append(0.0)
                state = self.next[state][token]
            self.finished[state] = self.held[state]
        self.fail = [0] * len(self.next)       # each state's longest proper suffix that is a state
        queue = deque([0])
        while queue:
            state = queue.popleft()
            for token, after in self.next[state].items():
                if state != 0:
                    self.fail[after] = self.step(self.fail[state], token)
                self.finished[after] += self.finished[self.fail[after]]
                queue.append(after)
        self._bonuses = {}

    def step(self, state, token):
        """The state after `token`; the blank keeps it."""
        if token == 0:
            return state
        while token not in self.next[state]:
            if state == 0:
                return 0
            state = self.fail[state]
        return self.next[state][token]

    def _row(self, state):
        # Any token that continues no word leads to the root.
        row = torch.full((self.vocab,), -self.held[state])
        suffix = state
        while True:
            for token in self.next[suffix]:
                after = self.step(state, token)
                row[token] = self.held[after] - self.held[state] + self.finished[after]
            if suffix == 0:
                break
            suffix = self.fail[suffix]
        row[0] = 0.0
        return row

    def bonuses(self, states, device):
        """(len(states), vocabulary) scores to add to every next token."""
        for s in set(states) - set(self._bonuses):
            self._bonuses[s] = self._row(s).to(device)
        return torch.stack([self._bonuses[s] for s in states])

    def final(self, state):
        """What a hypothesis that ends in `state` gets: the bonus of the word it has not finished, taken back."""
        return -self.held[state]
