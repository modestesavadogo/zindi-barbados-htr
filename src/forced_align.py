"""CTC forced alignment: given logits AND the known correct label, find which frames each
character occupies (as opposed to CTC decoding, which finds the label from the logits alone).

Standard approach: build the extended label sequence with blanks interleaved between every
symbol (including the ends), then run Viterbi (max, not sum) over the CTC trellis restricted
to that exact path. Used here to segment characters out of real line images for StackMix.
"""
import numpy as np

NEG_INF = -1e30


def ctc_forced_align(log_probs: np.ndarray, label: list, blank_idx: int = 0):
    """log_probs: (T, C) log-softmax scores. label: list of class indices (no blanks).

    Returns a list of (start_frame, end_frame) inclusive ranges, one per character in `label`,
    or None if the label cannot be aligned (T too short for the given label with repeats).
    """
    T, C = log_probs.shape
    ext = [blank_idx]
    for c in label:
        ext.append(c)
        ext.append(blank_idx)
    S = len(ext)  # 2*len(label) + 1

    if T < (S + 1) // 2:
        return None  # not enough frames even in the best case

    dp = np.full((T, S), NEG_INF, dtype=np.float64)
    # int64, not int8: numpy>=2.0's stricter type promotion (NEP 50) can overflow a narrow
    # dtype when mixed with plain Python ints during backtracking arithmetic below.
    bp = np.full((T, S), -1, dtype=np.int64)  # 0=stay, 1=from s-1, 2=from s-2

    dp[0, 0] = log_probs[0, ext[0]]
    if S > 1:
        dp[0, 1] = log_probs[0, ext[1]]

    for t in range(1, T):
        for s in range(S):
            best, arg = dp[t - 1, s], 0
            if s - 1 >= 0 and dp[t - 1, s - 1] > best:
                best, arg = dp[t - 1, s - 1], 1
            if s - 2 >= 0 and ext[s] != blank_idx and ext[s] != ext[s - 2] and dp[t - 1, s - 2] > best:
                best, arg = dp[t - 1, s - 2], 2
            if best <= NEG_INF:
                continue
            dp[t, s] = best + log_probs[t, ext[s]]
            bp[t, s] = arg

    end_s = S - 1 if dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2
    if dp[T - 1, end_s] <= NEG_INF:
        return None

    path = [0] * T
    s = int(end_s)
    for t in range(T - 1, -1, -1):
        path[t] = s
        if t == 0:
            break
        step = int(bp[t, s])
        s = s - step if step > 0 else s

    # extended index (2*i+1) is the i-th real character; collect its frame range
    spans = {}
    for t, s in enumerate(path):
        if s % 2 == 1:
            i = s // 2
            if i not in spans:
                spans[i] = [t, t]
            else:
                spans[i][1] = t

    if len(spans) != len(label):
        return None
    return [tuple(spans[i]) for i in range(len(label))]


def spans_to_pixel_boundaries(spans, num_frames, image_width):
    """Convert narrow per-character CTC spike spans into full-width, non-overlapping pixel
    crop boundaries, using the midpoint between consecutive character centers.

    CTC naturally plants a single confident spike per character (typically ~1 frame wide)
    rather than covering its true visual extent -- cropping directly on `spans` would yield
    useless slivers. Using inter-spike midpoints instead tiles the whole image contiguously,
    with each crop's width determined by its spacing from its neighbours.
    """
    wpf = image_width / num_frames
    centers = [wpf * (s + e + 1) / 2 for s, e in spans]
    bounds = [0.0]
    for a, b in zip(centers[:-1], centers[1:]):
        bounds.append((a + b) / 2)
    bounds.append(float(image_width))
    return [(int(round(bounds[i])), int(round(bounds[i + 1]))) for i in range(len(centers))]
