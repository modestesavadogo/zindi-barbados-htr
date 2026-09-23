"""Character n-gram LM with interpolated modified Kneser-Ney smoothing.

Motivation (found via oracle-rescoring diagnostic): 92% of remaining decode errors are cases
where the model's visual+LM score genuinely prefers the wrong hypothesis over the truth -- not
a beam-search/search-width problem. The current LM (stupid backoff, src/lm.py) is a crude
approximation; proper KN smoothing is the standard fix and should score the true continuation
more accurately relative to plausible-but-wrong alternatives, without touching decode search at all.
"""
import math
import pickle
from collections import defaultdict

BOS = "\x02"


class KNCharLM:
    def __init__(self, order: int = 6, discount: float = 0.75):
        self.order = order
        self.discount = discount
        # counts[k][context] -> Counter-like dict of next-char -> count, for k-gram contexts (k=0..order-1 chars of context)
        self.counts = [defaultdict(lambda: defaultdict(int)) for _ in range(order)]
        # continuation counts for the lowest order: for each char, number of DISTINCT (order-1)-contexts it follows
        self.continuation_contexts = defaultdict(set)
        self.vocab = set()

    def fit(self, texts):
        for text in texts:
            self.vocab.update(text)
            padded = BOS * (self.order - 1) + text
            for i in range(self.order - 1, len(padded)):
                char = padded[i]
                for k in range(self.order):  # k = context length used (0..order-1)
                    ctx = padded[i - k:i] if k > 0 else ""
                    self.counts[k][ctx][char] += 1
                lowest_ctx = padded[i - 1:i] if self.order > 1 else ""
                self.continuation_contexts[char].add(lowest_ctx)
        self.vocab_size = max(len(self.vocab), 1)
        self._total_continuation_types = sum(len(v) for v in self.continuation_contexts.values())
        return self

    def _continuation_prob(self, char):
        # P_continuation(char) = (# distinct contexts char follows) / (# distinct (context,char) pairs total)
        num = len(self.continuation_contexts.get(char, ()))
        denom = max(self._total_continuation_types, 1)
        if num == 0:
            return 1.0 / self.vocab_size  # never seen -- uniform floor
        return num / denom

    def logprob(self, context: str, char: str) -> float:
        p = self._prob_kn(context, char, self.order - 1)
        return math.log(max(p, 1e-12))

    def _prob_kn(self, context: str, char: str, k: int) -> float:
        """Interpolated KN probability using a context of length k (k=0 is the continuation base case)."""
        if k == 0:
            return self._continuation_prob(char)

        ctx = context[-k:] if k <= len(context) else BOS * (k - len(context)) + context
        ctx_counts = self.counts[k].get(ctx)
        if not ctx_counts:
            return self._prob_kn(context, char, k - 1)

        total = sum(ctx_counts.values())
        c = ctx_counts.get(char, 0)
        discounted = max(c - self.discount, 0.0) / total
        n_distinct_continuations = len(ctx_counts)  # number of distinct chars seen after this context
        lam = (self.discount * n_distinct_continuations) / total
        return discounted + lam * self._prob_kn(context, char, k - 1)

    def score_text(self, text: str) -> float:
        total = 0.0
        for i, ch in enumerate(text):
            total += self.logprob(text[:i], ch)
        return total

    def perplexity(self, texts) -> float:
        total_lp, n = 0.0, 0
        for t in texts:
            total_lp += self.score_text(t)
            n += len(t)
        return math.exp(-total_lp / max(n, 1))

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)
