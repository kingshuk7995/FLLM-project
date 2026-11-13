"""Online, per-sequence logical cache used by routing overrides and simulator-in-the-loop generation.

`sim.cache.simulate` replays a finished trace. This class makes the same decisions one event at a time, so the
routing rules can look at the resident set while a sequence is still being generated.
tests/test_policies.py checks that the two agree.
"""

from __future__ import annotations

import numpy as np

KNOWN = ("fifo", "lru", "prob_belady")


class LogicalCache:
    """Per-layer slots for one sequence. access() returns the number of demand misses of an event."""

    def __init__(self, capacity, n_layers=30, n_experts=128, policy="lru", demote=None):
        assert policy in KNOWN, policy
        self.L, self.E, self.policy = n_layers, n_experts, policy
        self.caps = (
            np.full(n_layers, capacity, dtype=np.int64) if np.isscalar(capacity) else np.asarray(capacity, np.int64)
        )
        self.res = np.zeros((n_layers, n_experts), dtype=bool)
        self.ins = np.zeros((n_layers, n_experts), dtype=np.int64)
        self.last = np.zeros((n_layers, n_experts), dtype=np.int64)
        self.count = np.zeros(n_layers, dtype=np.int64)
        self.tick = 1
        self.demote = demote
        self.demoted = np.zeros((n_layers, n_experts), dtype=bool)

    def resident(self, l):
        return self.res[l]

    def _victim(self, l, protected, score):
        cand = np.flatnonzero(self.res[l] & ~protected)
        dem = self.demoted[l][cand]
        if dem.any():
            cand = cand[dem]
        if self.policy == "fifo":
            keys = self.ins[l][cand]
        elif self.policy == "lru":
            keys = self.last[l][cand]
        else:  # prob_belady: lowest score, ties LRU
            keys = np.lexsort((self.last[l][cand], score[cand] if score is not None else np.zeros(len(cand))))
            return int(cand[keys[0]])
        return int(cand[np.argmin(keys)])

    def access(self, l, experts, score=None):
        """Access a set of expert ids, in ascending id order like the simulator."""
        experts = np.sort(np.asarray(experts))
        protected = np.zeros(self.E, dtype=bool)
        protected[experts] = True
        for e in experts:  # hits first
            if self.res[l, e]:
                self.tick += 1
                self.last[l, e] = self.tick
                self.demoted[l, e] = False
        misses = 0
        for e in experts:
            if self.res[l, e]:
                continue
            misses += 1
            if self.count[l] >= self.caps[l]:
                v = self._victim(l, protected, score)
                self.res[l, v] = False
                self.demoted[l, v] = False
                self.count[l] -= 1
            self.res[l, e] = True
            self.count[l] += 1
            self.tick += 1
            self.ins[l, e] = self.tick
            self.last[l, e] = self.tick
            self.demoted[l, e] = False
        return misses

    def prefill(self, l, experts):
        """Original report's prefill rule: the prompt's distinct experts, one at a time, ascending id."""
        return sum(self.access(l, [int(e)]) for e in np.sort(np.unique(experts)))

    def start_answer(self):
        """End of thinking: experts marked as thinking-only in the phase table become the first victims."""
        if self.demote is not None:
            self.demoted |= self.res & self.demote
