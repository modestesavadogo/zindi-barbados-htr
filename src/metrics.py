"""CER / WER via Levenshtein edit distance (no external deps)."""

def edit_distance(a: list, b: list) -> int:
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, m + 1):
            cur = dp[j]
            dp[j] = prev if a[i - 1] == b[j - 1] else 1 + min(prev, dp[j - 1], dp[j])
            prev = cur
    return dp[m]


def cer(pred: str, ref: str) -> float:
    if len(ref) == 0:
        return 0.0 if len(pred) == 0 else 1.0
    return edit_distance(list(pred), list(ref)) / len(ref)


def wer(pred: str, ref: str) -> float:
    ref_words = ref.split()
    if len(ref_words) == 0:
        return 0.0 if len(pred.split()) == 0 else 1.0
    return edit_distance(pred.split(), ref_words) / len(ref_words)


def corpus_cer_wer(preds: list[str], refs: list[str]) -> tuple[float, float]:
    """DEPRECATED naming: this is the macro-average (mean of per-sample ratios), which does
    NOT match the competition's actual metric. Kept only for backward comparison. Use
    weighted_corpus_cer_wer for anything that should track the real leaderboard score.
    """
    cers = [cer(p, r) for p, r in zip(preds, refs)]
    wers = [wer(p, r) for p, r in zip(preds, refs)]
    return sum(cers) / len(cers), sum(wers) / len(wers)


def weighted_corpus_cer_wer(preds: list[str], refs: list[str]) -> tuple[float, float]:
    """Micro-averaged CER/WER: total edit distance over total reference length, summed across
    the whole corpus. This is what "longer reference transcriptions are weighted more heavily"
    in the official rules describes -- a long line's errors count proportionally more than a
    short line's, which a per-sample mean (macro-average) does NOT reproduce.
    """
    char_ed = char_len = word_ed = word_len = 0
    for p, r in zip(preds, refs):
        char_ed += edit_distance(list(p), list(r))
        char_len += max(len(r), 1)
        rw, pw = r.split(), p.split()
        word_ed += edit_distance(pw, rw)
        word_len += max(len(rw), 1)
    return char_ed / char_len, word_ed / word_len
