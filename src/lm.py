"""Character n-gram language model with stupid backoff, trained on competition transcriptions.

Used to score candidate prefixes during CTC beam search. The corpus is highly formulaic legal
boilerplate (~0.8 bits/char at 7-gram), so even a simple count-based LM carries a lot of signal.
"""
import math
import pickle
from collections import defaultdict

BOS = "\x02"


class CharNgramLM:
    def __init__(self, order: int = 8, backoff: float = 0.4):
        self.order = order
        self.backoff = backoff
        self.ctx_counts = [defaultdict(int) for _ in range(order + 1)]
        self.ngram_counts = [defaultdict(int) for _ in range(order + 1)]
        self.vocab = set()

    def fit(self, texts):
        for text in texts:
            self.vocab.update(text)
            padded = BOS * (self.order - 1) + text
            for i in range(self.order - 1, len(padded)):
                char = padded[i]
                for k in range(1, self.order + 1):
                    ctx = padded[i - k + 1:i]
                    self.ctx_counts[k][ctx] += 1
                    self.ngram_counts[k][ctx + char] += 1
        self.vocab_size = max(len(self.vocab), 1)
        return self

    def logprob(self, context: str, char: str) -> float:
        """log P(char | context) with stupid backoff from the longest available order."""
        ctx = context[-(self.order - 1):] if self.order > 1 else ""
        ctx = BOS * (self.order - 1 - len(ctx)) + ctx
        penalty = 0.0
        for k in range(self.order, 0, -1):
            sub = ctx[len(ctx) - (k - 1):] if k > 1 else ""
            denom = self.ctx_counts[k][sub]
            if denom > 0:
                num = self.ngram_counts[k][sub + char]
                if num > 0:
                    return penalty + math.log(num / denom)
            penalty += math.log(self.backoff)
        # unseen character at every order
        return penalty + math.log(1.0 / self.vocab_size)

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
