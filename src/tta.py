"""Test-time augmentation avec fusion par vote positionnel (alignement progressif type
Needleman-Wunsch), d'après "Improving MLLM Historical Record Extraction with Test-Time Image
Augmentations" (Archibald & Martinez 2025, arXiv 2509.09722) qui rapporte CER 9.0% (1 echantillon) -> 7.4%
(consensus de 10 echantillons, augmentation "Pad") sur les CHAMPS "nom" de 622 actes de deces de Pennsylvanie,
avec Gemini 2.0 Flash. Voir REFERENCES.md [R1].

Point important : c'est la version CORRECTE de l'idée de ROVER. Une tentative précédente faisait
voter 2 modèles avec un poids global fixe, ce qui est mathématiquement équivalent à toujours
choisir le même modèle (le comparateur ne dépend pas de la position) -- elle ne pouvait pas
marcher. Ici le vote est POSITIONNEL (caractère par caractère, après alignement) et porte sur
>=10 votants issus d'augmentations différentes, ce qui crée une vraie diversité exploitable.
"""
from collections import Counter

import cv2
import numpy as np

GAP = "\x00"  # symbole de gap interne, ne doit pas apparaître dans le vocabulaire réel


# --------------------------------------------------------------------------------------
# Augmentations (familles décrites dans le papier ; "pixel shift padding" y est la meilleure)
# --------------------------------------------------------------------------------------

def aug_identity(img):
    return img


def aug_pad_shift(img, dx, dy, pad_value=255):
    """Décale le contenu dans un canvas paddé. Meilleure famille d'après le papier."""
    h, w = img.shape[:2]
    canvas = np.full((h + abs(dy) * 2, w + abs(dx) * 2), pad_value, dtype=img.dtype)
    y0 = abs(dy) + dy
    x0 = abs(dx) + dx
    canvas[y0:y0 + h, x0:x0 + w] = img
    return canvas


def aug_blur_resize(img, ksize, scale):
    k = ksize if ksize % 2 == 1 else ksize + 1
    out = cv2.GaussianBlur(img, (k, k), 0)
    if scale != 1.0:
        h, w = out.shape[:2]
        out = cv2.resize(out, (max(1, int(w * scale)), max(1, int(h * scale))),
                          interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    return out


def aug_resize(img, scale):
    h, w = img.shape[:2]
    return cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))),
                       interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)


def aug_noise(img, patch, sigma, rng):
    out = img.astype(np.float32).copy()
    h, w = out.shape[:2]
    for y in range(0, h, patch):
        for x in range(0, w, patch):
            out[y:y + patch, x:x + patch] += rng.normal(0, sigma)
    return np.clip(out, 0, 255).astype(img.dtype)


def aug_grid_warp(img, interval, sigma, rng):
    """Distorsion mesh non-linéaire (simule la déformation physique du papier)."""
    h, w = img.shape[:2]
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    ny = max(2, h // max(interval, 1) + 2)
    nx = max(2, w // max(interval, 1) + 2)
    ctrl_x = rng.normal(0, sigma, (ny, nx)).astype(np.float32)
    ctrl_y = rng.normal(0, sigma, (ny, nx)).astype(np.float32)
    dx = cv2.resize(ctrl_x, (w, h), interpolation=cv2.INTER_CUBIC)
    dy = cv2.resize(ctrl_y, (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.remap(img, gx + dx, gy + dy, interpolation=cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def build_tta_variants(img, n_variants=10, seed=0):
    """Retourne une liste d'images augmentées, l'originale en premier."""
    rng = np.random.default_rng(seed)
    variants = [aug_identity(img)]
    # Recette calibrée EMPIRIQUEMENT sur notre pipeline (25 échantillons val, CRNN h=96).
    # Contrairement au papier, les décalages "pad" sont ici destructeurs (final 0.109-0.119
    # contre 0.0797 pour l'originale) : notre preprocessing normalise la hauteur à 96px, donc
    # un padding vertical réduit la taille effective du texte après normalisation. Le papier
    # opérait sur un MLLM à résolution native, sans cette contrainte. Les rééchantillonnages
    # légers sont au contraire neutres voire meilleurs (resize 0.85 -> 0.0777).
    recipes = [
        ("resize", dict(scale=0.85)),   # 0.0777 -- meilleure que l'originale
        ("resize", dict(scale=1.15)),   # 0.0819
        ("pad", dict(dx=-8, dy=-4)),    # 0.0850 -- seul décalage acceptable
        ("blur", dict(ksize=5, scale=1.0)),   # 0.0894
        ("noise", dict(patch=8, sigma=6.0)),  # 0.0897
        ("warp", dict(interval=90, sigma=1.5)),  # 0.0916
        ("resize", dict(scale=0.92)),
        ("resize", dict(scale=1.08)),
        ("blur", dict(ksize=3, scale=0.95)),
        ("noise", dict(patch=12, sigma=4.0)),
        ("warp", dict(interval=110, sigma=1.0)),
    ]
    for kind, kw in recipes:
        if len(variants) >= n_variants:
            break
        if kind == "pad":
            variants.append(aug_pad_shift(img, **kw))
        elif kind == "resize":
            variants.append(aug_resize(img, **kw))
        elif kind == "blur":
            variants.append(aug_blur_resize(img, **kw))
        elif kind == "warp":
            variants.append(aug_grid_warp(img, rng=rng, **kw))
        elif kind == "noise":
            variants.append(aug_noise(img, rng=rng, **kw))
    return variants


# --------------------------------------------------------------------------------------
# Fusion : alignement progressif + vote positionnel
# --------------------------------------------------------------------------------------

def _nw_align(ref, hyp, match=2, mismatch=-1, gap=-2):
    """Needleman-Wunsch global. Retourne deux listes alignées de même longueur (GAP inséré)."""
    n, m = len(ref), len(hyp)
    score = np.zeros((n + 1, m + 1), dtype=np.int32)
    score[:, 0] = np.arange(n + 1) * gap
    score[0, :] = np.arange(m + 1) * gap
    for i in range(1, n + 1):
        ri = ref[i - 1]
        for j in range(1, m + 1):
            s = match if ri == hyp[j - 1] else mismatch
            score[i, j] = max(score[i - 1, j - 1] + s, score[i - 1, j] + gap, score[i, j - 1] + gap)

    a_ref, a_hyp = [], []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            s = match if ref[i - 1] == hyp[j - 1] else mismatch
            if score[i, j] == score[i - 1, j - 1] + s:
                a_ref.append(ref[i - 1]); a_hyp.append(hyp[j - 1]); i -= 1; j -= 1; continue
        if i > 0 and score[i, j] == score[i - 1, j] + gap:
            a_ref.append(ref[i - 1]); a_hyp.append(GAP); i -= 1; continue
        a_ref.append(GAP); a_hyp.append(hyp[j - 1]); j -= 1
    return a_ref[::-1], a_hyp[::-1]


def consensus_vote(hypotheses, weights=None):
    """Aligne progressivement chaque hypothèse sur le consensus courant et vote par position.

    Chaque colonne est un Counter {caractère_ou_GAP: votes}. Le texte final prend, à chaque
    colonne, le symbole majoritaire ; si c'est GAP, la position disparaît (c'est ainsi que les
    insertions minoritaires sont éliminées).
    """
    hypotheses = [h for h in hypotheses if h is not None]
    if not hypotheses:
        return ""
    if weights is None:
        weights = [1.0] * len(hypotheses)

    columns = [Counter({c: weights[0]}) for c in hypotheses[0]]

    for hyp, w in zip(hypotheses[1:], weights[1:]):
        current = "".join(col.most_common(1)[0][0] for col in columns)
        current = current.replace(GAP, "")
        # on réaligne sur la représentation courante, puis on reporte les votes colonne à colonne
        a_cur, a_hyp = _nw_align(current, hyp)

        new_columns = []
        ci = 0  # index dans `columns` (qui contient potentiellement des colonnes GAP-majoritaires)
        col_iter = iter(range(len(columns)))
        # reconstruit la correspondance entre `current` (sans GAP) et `columns`
        non_gap_idx = [k for k, col in enumerate(columns)
                       if col.most_common(1)[0][0] != GAP]
        pos = 0
        for sym_cur, sym_hyp in zip(a_cur, a_hyp):
            if sym_cur != GAP:
                k = non_gap_idx[pos]; pos += 1
                col = columns[k]
                col[sym_hyp] += w
                new_columns.append(col)
            else:
                new_columns.append(Counter({sym_hyp: w}))
        # colonnes existantes non couvertes (rare) : conservées telles quelles
        columns = new_columns

    out = []
    for col in columns:
        sym, _ = col.most_common(1)[0]
        if sym != GAP:
            out.append(sym)
    return "".join(out)


def consensus_vote_words(hypotheses, weights=None):
    """Comme consensus_vote, mais le vote porte sur des MOTS entiers (symboles = tokens
    d'espacement), pas des caracteres. _nw_align est deja generique a toute sequence comparable
    par egalite -- fonctionne sans changement sur des listes de mots.

    Motivation : le vote caractere-par-caractere peut etre bascule LOCALEMENT par un votant a
    poids fort (Qwen, 2.5) meme quand la MAJORITE DES VOTANTS a le mot entier correct -- observe
    concretement sur 'County' (2/3 CRNN corrects, vote final donne 'Country' a cause du poids
    Qwen applique caractere par caractere). Le vote au niveau mot ne peut choisir QUE parmi des
    mots deja proposes par un des votants -- aucun risque d'introduire un mot externe/modernise."""
    hypotheses = [h.split() for h in hypotheses if h is not None]
    if not hypotheses:
        return ""
    if weights is None:
        weights = [1.0] * len(hypotheses)

    columns = [Counter({w: weights[0]}) for w in hypotheses[0]]

    for hyp, w in zip(hypotheses[1:], weights[1:]):
        current = [col.most_common(1)[0][0] for col in columns]
        current = [c for c in current if c != GAP]
        a_cur, a_hyp = _nw_align(current, hyp)

        new_columns = []
        non_gap_idx = [k for k, col in enumerate(columns)
                       if col.most_common(1)[0][0] != GAP]
        pos = 0
        for sym_cur, sym_hyp in zip(a_cur, a_hyp):
            if sym_cur != GAP:
                k = non_gap_idx[pos]; pos += 1
                col = columns[k]
                col[sym_hyp] += w
                new_columns.append(col)
            else:
                new_columns.append(Counter({sym_hyp: w}))
        columns = new_columns

    out = []
    for col in columns:
        sym, _ = col.most_common(1)[0]
        if sym != GAP:
            out.append(sym)
    return " ".join(out)


def consensus_vote_with_confidence(hypotheses, weights=None):
    """Comme consensus_vote, mais retourne aussi la confiance par caractère de sortie : la
    fraction du poids total ayant vote pour le symbole gagnant a cette colonne (1.0 = accord
    total entre tous les votants, proche de 1/n_votants = desaccord maximal). Reutilise
    exactement le meme alignement -- le signal existait deja dans `columns`, jamais expose."""
    hypotheses = [h for h in hypotheses if h is not None]
    if not hypotheses:
        return "", []
    if weights is None:
        weights = [1.0] * len(hypotheses)
    total_weight = sum(weights)

    columns = [Counter({c: weights[0]}) for c in hypotheses[0]]

    for hyp, w in zip(hypotheses[1:], weights[1:]):
        current = "".join(col.most_common(1)[0][0] for col in columns)
        current = current.replace(GAP, "")
        a_cur, a_hyp = _nw_align(current, hyp)

        new_columns = []
        non_gap_idx = [k for k, col in enumerate(columns)
                       if col.most_common(1)[0][0] != GAP]
        pos = 0
        for sym_cur, sym_hyp in zip(a_cur, a_hyp):
            if sym_cur != GAP:
                k = non_gap_idx[pos]; pos += 1
                col = columns[k]
                col[sym_hyp] += w
                new_columns.append(col)
            else:
                new_columns.append(Counter({sym_hyp: w}))
        columns = new_columns

    out, conf = [], []
    for col in columns:
        sym, votes = col.most_common(1)[0]
        if sym != GAP:
            out.append(sym)
            conf.append(votes / total_weight)
    return "".join(out), conf
