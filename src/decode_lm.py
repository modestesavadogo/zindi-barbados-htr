"""CTC prefix beam search with an optional character n-gram LM.

Ranking score for a prefix is
    logsumexp(log_p_blank, log_p_nonblank) + alpha * lm_logprob + beta * word_count
where alpha weights the language model and beta is a word-insertion bonus that offsets the
LM's inherent bias against emitting more words.

All arithmetic is in log space: over T~260 frames, accumulating raw probabilities underflows.
"""
import math
import numpy as np

NEG_INF = -1e30


def _logsumexp2(a: float, b: float) -> float:
    if a <= NEG_INF:
        return b
    if b <= NEG_INF:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def log_softmax(logits: np.ndarray) -> np.ndarray:
    m = logits.max(axis=1, keepdims=True)
    shifted = logits - m
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def beam_search_lm(logits, vocab, lm=None, alpha=0.0, beta=0.0,
                   beam_width=16, top_k=6, blank_idx=0, blank_skip_logp=math.log(0.98),
                   return_nbest=None):
    """Decode one sample. `logits` is (T, num_classes) raw scores.

    Frames where the blank probability exceeds `blank_skip_logp` are collapsed without
    expanding the beam -- in CTC most frames are near-certain blank, so this is a large
    speedup and leaves the ranking essentially unchanged.
    """
    logp = log_softmax(np.asarray(logits, dtype=np.float32))
    T, V = logp.shape
    top_k = min(top_k, V)

    # prefix -> [log_p_blank, log_p_nonblank, lm_score, word_count]
    beams = {(): [0.0, NEG_INF, 0.0, 0]}

    for t in range(T):
        frame = logp[t]
        if frame[blank_idx] > blank_skip_logp:
            lb = frame[blank_idx]
            for pref, st in beams.items():
                st[0] = _logsumexp2(st[0], st[1]) + lb
                st[1] = NEG_INF
            continue

        cand = np.argpartition(frame, -top_k)[-top_k:]
        new_beams = {}

        for pref, (lp_b, lp_nb, lm_s, nw) in beams.items():
            lp_tot = _logsumexp2(lp_b, lp_nb)
            last = pref[-1] if pref else None

            for c in cand:
                c = int(c)
                lp_c = float(frame[c])
                if lp_c <= NEG_INF:
                    continue

                if c == blank_idx:
                    ent = new_beams.setdefault(pref, [NEG_INF, NEG_INF, lm_s, nw])
                    ent[0] = _logsumexp2(ent[0], lp_tot + lp_c)
                    continue

                if c == last:
                    # same char with no blank between: collapses into the existing prefix
                    ent = new_beams.setdefault(pref, [NEG_INF, NEG_INF, lm_s, nw])
                    ent[1] = _logsumexp2(ent[1], lp_nb + lp_c)
                    # a genuine repeated character requires the blank-ending path
                    npref = pref + (c,)
                    ns, nwc = _extend_lm(lm, vocab, pref, c, lm_s, nw)
                    ent2 = new_beams.setdefault(npref, [NEG_INF, NEG_INF, ns, nwc])
                    ent2[1] = _logsumexp2(ent2[1], lp_b + lp_c)
                else:
                    npref = pref + (c,)
                    ns, nwc = _extend_lm(lm, vocab, pref, c, lm_s, nw)
                    ent = new_beams.setdefault(npref, [NEG_INF, NEG_INF, ns, nwc])
                    ent[1] = _logsumexp2(ent[1], lp_tot + lp_c)

        if not new_beams:
            continue
        scored = sorted(
            new_beams.items(),
            key=lambda kv: -(_logsumexp2(kv[1][0], kv[1][1]) + alpha * kv[1][2] + beta * kv[1][3]),
        )
        beams = dict(scored[:beam_width])

    def _score(kv):
        return _logsumexp2(kv[1][0], kv[1][1]) + alpha * kv[1][2] + beta * kv[1][3]

    if return_nbest:
        # Le beam search maintient `beam_width` hypothèses complètes mais on n'en renvoie
        # habituellement qu'une : les autres sont jetées. Les exposer permet un rescoring
        # externe (par ex. par un modèle d'architecture différente) sans re-décoder.
        ranked = sorted(beams.items(), key=lambda kv: -_score(kv))
        return [("".join(vocab[i] for i in pref), _score((pref, st)))
                for pref, st in ranked[:return_nbest]]

    best = max(beams.items(), key=_score)[0]
    return "".join(vocab[i] for i in best)


def _extend_lm(lm, vocab, pref, c, lm_score, word_count):
    """LM score and word count after appending character index `c` to `pref`.

    Only the last (order-1) characters can affect an n-gram LM, so the context is sliced
    rather than rebuilt from the whole prefix.
    """
    ch = vocab[c]
    if lm is None:
        return lm_score, word_count + (1 if ch == " " else 0)
    tail = pref[-(lm.order - 1):] if lm.order > 1 else ()
    context = "".join(vocab[i] for i in tail)
    return lm_score + lm.logprob(context, ch), word_count + (1 if ch == " " else 0)


def greedy_decode(logits, vocab, blank_idx=0):
    idx = np.asarray(logits).argmax(axis=1)
    out, prev = [], None
    for i in idx:
        i = int(i)
        if i != prev and i != blank_idx:
            out.append(vocab[i])
        prev = i
    return "".join(out)
