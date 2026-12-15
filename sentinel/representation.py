"""Learn observation equivalence from action-conditioned sensory responses."""
from collections import defaultdict
from dataclasses import dataclass
import random


@dataclass(frozen=True)
class Probe:
    token: str
    action: int
    bit: int


class AliasWorld:
    """Opaque tokens are randomized aliases of two latent response profiles."""
    def __init__(self, seed):
        rng = random.Random(seed)
        self._tokens = tuple("sensor-%02x" % i for i in range(8))
        group = [0]*4 + [1]*4
        rng.shuffle(group)
        self._groups = dict(zip(self._tokens, group))

    @property
    def tokens(self):
        return self._tokens

    def dataset(self, seed, repetitions):
        if repetitions < 1:
            raise ValueError("positive repetitions required")
        rng = random.Random(seed)
        rows = [Probe(t, a, int(rng.random() < (0.9 if a == self._groups[t] else 0.1)))
                for t in self.tokens for a in (0, 1) for _ in range(repetitions)]
        rng.shuffle(rows)
        return tuple(rows)


class Representation:
    """Complete-link clustering of learned response signatures.

    No latent class labels or token spelling features are used.
    """
    def __init__(self, rows, threshold=0.3):
        if not 0 <= threshold <= 1:
            raise ValueError("invalid threshold")
        counts = defaultdict(lambda: [0, 0])
        for r in rows:
            if r.action not in (0, 1) or r.bit not in (0, 1):
                raise ValueError("binary action and outcome required")
            counts[r.token, r.action][r.bit] += 1
        self.tokens = sorted({t for t, _ in counts})
        if not self.tokens:
            raise ValueError("empty representation data")
        if any(not sum(counts[t,a]) for t in self.tokens for a in (0,1)):
            raise ValueError("each token requires both action arms")
        self.profiles = {}
        for t in self.tokens:
            self.profiles[t] = tuple((counts[t,a][1]+1)/(sum(counts[t,a])+2) for a in (0,1))
        clusters = [[t] for t in self.tokens]

        def distance(c, d):
            return max(abs(self.profiles[x][a]-self.profiles[y][a])
                       for x in c for y in d for a in (0,1))

        while len(clusters) > 1:
            delta, i, j = min((distance(c,d), i,j)
                              for i,c in enumerate(clusters) for j,d in enumerate(clusters) if i<j)
            if delta > threshold:
                break
            clusters[i].extend(clusters.pop(j))
        self.clusters = tuple(tuple(sorted(c)) for c in clusters)
        self.mapping = {t: i for i,c in enumerate(self.clusters) for t in c}
        self.pooled = {}
        for i,c in enumerate(self.clusters):
            for a in (0,1):
                n = sum(sum(counts[t,a]) for t in c)
                k = sum(counts[t,a][1] for t in c)
                self.pooled[i,a] = (k+1)/(n+2)

    def predict(self, token, action, *, pooled=True):
        if action not in (0,1):
            raise ValueError("invalid action")
        if token not in self.mapping:
            return 0.5
        return self.pooled[self.mapping[token],action] if pooled else self.profiles[token][action]
