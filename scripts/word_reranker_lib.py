"""Reranker APPRIS au niveau du MOT (v2 : substitutions + insertions + suppressions -- v1 ne gerait que les
substitutions, ~18% des erreurs de mots (la segmentation) restaient hors de portee).

Principe general (mêmes garde-fous que le reranker de ligne qui a fonctionne : GBR appris, validation croisee
PAR LIGNE, "ne rien changer" toujours evalue comme une option a part entiere, jamais un remplacement force) :

1. Base = texte de ligne deja choisi par le reranker de ligne actuel (rerank_lib8/9/10), PAS le texte brut d'un
   seul candidat.
2. Pour chaque ligne, alignement MOT PAR MOT (Needleman-Wunsch, _nw_align) entre la base et chacune des 11
   sources (8 candidats VLM + 3 CRNN). Chaque colonne d'alignement devient une CASE, de l'un des 3 types :
     - substitution (pos) : le mot bw[pos] est remplace par un autre -> options = {mot de base} u {proposes}
     - suppression   (pos) : une source ne voit PAS le mot bw[pos]  -> options = {mot de base (garder), "" (supprimer)}
     - insertion     (pos) : une source voit un mot supplementaire AVANT bw[pos] -> options = {"" (rien), mots proposes}
3. Etiquette = 1 pour l'option qui correspond a la REFERENCE a cette meme case (alignement base<->reference,
   meme mecanique -- "pos" est toujours l'index dans la base, donc coherent entre alignements), 0 sinon.
4. Caracteristiques par (case, option) : vote (combien de sources la proposent, VLM vs CRNN separement),
   distance de caracteres a la base, vocabulaire d'entrainement (presence, frequence), variation de longueur.
   SUBSTITUTIONS SEULEMENT : + vraisemblance CTC LOCALE (alignement force, fenetre du mot de base, sous chaque
   CRNN) -- signal qui a fait passer le gain CV de +0.0017 a +0.0040 en v1. Pas encore etendu aux insertions/
   suppressions (pas de fenetre de frames naturelle pour un mot qui n'existe pas dans la base) : limite assumee,
   pas cachee.
5. GradientBoostingClassifier, un modele PAR TYPE de case (les substitutions ont des caracteristiques
   supplementaires, melanger degraderait les deux), validation croisee PAR LIGNE, metrique = formule exacte.
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from split import split_train_val                  # noqa: E402
from metrics import edit_distance                   # noqa: E402
from tta import _nw_align, GAP                        # noqa: E402
import rerank_lib10 as LR                              # noqa: E402  (reranker de ligne : 8 candidats + CTC, meilleure config connue)
import rerank_lib10 as _LR10                            # noqa: E402  (lsm, ctc_nll, VOC, CRDIR -- alias explicite)
from forced_align import ctc_forced_align                # noqa: E402

CRNNS = LR.CRNNS
SOURCE_NAMES = LR.NAMES + CRNNS   # 8 VLM + 3 CRNN = 11 sources de vote
WORD_CTC_CRNNS = CRNNS
MAX_CRNN_VOTERS = 4   # stackmix, h128, v13, xheight (les 4 voix textuelles possibles ; v9/v8 : CTC seulement)
USE_AGREE = False   # v44 : feature "mot deja lu ailleurs avec accord total des sources" (voir attach_agreed_counts)
WORD_LM = None   # WordBigramLM optionnel ; assigne par le script appelant avant training_rows/apply_line
PAD_FRAMES = 2
KINDS = ("sub", "del", "ins")


def _nd(a, b):
    return edit_distance(list(a), list(b)) / max(len(a), len(b), 1)


def align_slots(base_words, other_words):
    """Alignement NW base<->other -> [(pos, kind, mot_base_ou_None, mot_autre_ou_None), ...].
    pos = index dans base_words ; pour 'ins', pos = "avant bw[pos]" (peut valoir len(base_words), fin de ligne)."""
    a, b = _nw_align(base_words, other_words)
    pos = 0
    out = []
    for x, y in zip(a, b):
        if x == y:
            pos += 1; continue
        if x == GAP:
            if y: out.append((pos, "ins", None, y))
            continue
        if y == GAP:
            out.append((pos, "del", x, None)); pos += 1; continue
        out.append((pos, "sub", x, y)); pos += 1
    return out


def _load_train_vocab():
    tr, _ = split_train_val(str(ROOT / "data/raw/Train.csv"))
    return Counter(w for t in tr.Target.astype(str) for w in t.split())


BOS, EOS = "\x02", "\x03"


class WordBigramLM:
    """Modele de langage bigramme au niveau du MOT, stupid backoff (meme principe que src/lm.py au niveau
    caractere), entraine UNIQUEMENT sur les 3621 lignes d'ENTRAINEMENT (jamais le val, aucune fuite possible).
    Jamais exploite jusqu'ici dans le reranker : toutes les caracteristiques precedentes regardent le mot
    lui-meme et les votes entre sources, jamais si la phrase a un sens (accord contexte gauche/droite)."""
    def __init__(self, backoff=0.4):
        self.backoff = backoff
        self.uni = Counter(); self.bi = Counter(); self.total = 0

    def fit(self, texts):
        for t in texts:
            ws = [BOS] + t.split() + [EOS]
            for w in ws:
                self.uni[w] += 1; self.total += 1
            for a, b in zip(ws, ws[1:]):
                self.bi[(a, b)] += 1
        return self

    def logp(self, prev, w):
        """log P(w | prev), stupid backoff vers l'unigramme si le bigramme est inconnu."""
        import math
        c_prev = self.uni.get(prev, 0)
        if c_prev > 0 and self.bi.get((prev, w), 0) > 0:
            return math.log(self.bi[(prev, w)] / c_prev)
        uf = self.uni.get(w, 0)
        if uf > 0:
            return math.log(self.backoff) + math.log(uf / self.total)
        return math.log(self.backoff) + math.log(0.5 / self.total)   # mot totalement inconnu : penalite forte


def _load_word_lm():
    tr, _ = split_train_val(str(ROOT / "data/raw/Train.csv"))
    return WordBigramLM().fit(tr.Target.astype(str).tolist())


def _lm_feats(lm, slot, option):
    left = slot.get("left", BOS); right = slot.get("right", EOS)
    opt_words = (option.split() or [""]) if option.strip() else []
    if not opt_words:                              # option vide (suppression/pas d'insertion) : juste left->right
        return [lm.logp(left, right), 0.0, 0.0]
    first, last = opt_words[0], opt_words[-1]
    left_lp = lm.logp(left, first)
    right_lp = lm.logp(last, right)
    internal = sum(lm.logp(a, b) for a, b in zip(opt_words, opt_words[1:])) if len(opt_words) > 1 else 0.0
    return [left_lp, right_lp, left_lp + right_lp + internal]


def build_lines(ids, base_texts, cand_texts, crnn_texts, ref_texts=None, crnn_sources_by_line=None):
    """Construit, pour chaque ligne, les cases des 3 types (sub/del/ins) avec leurs propositions par source, et
    l'etiquette (mot correct, ou "" pour del/ins, ou None si aucune source n'a la bonne reponse a cette case).

    crnn_sources_by_line : {id: [noms de CRNN a utiliser comme VOTANTS pour cette ligne]}, par defaut CRNNS
    (les 3 de l'arbitrage) pour toutes -- permet d'exclure les CRNN contamines sur les lignes ou ils ont fuite
    (cf. scripts/build_extended_val.py) sans toucher aux autres lignes. n_sources = len(VLM) + len(CRNN de cette
    ligne) est stocke DANS chaque case pour normaliser correctement les caracteristiques de vote (featurize)."""
    lines = {}
    for i in ids:
        base = base_texts[i]; bw = base.split()
        slots = {k: {} for k in KINDS}
        crnns_i = crnn_sources_by_line.get(i, CRNNS) if crnn_sources_by_line else CRNNS
        n_src = len(LR.NAMES) + len(crnns_i)

        def add(pos, kind, bword, oword, source):
            if pos not in slots[kind]:
                left = bw[pos - 1] if pos > 0 else BOS
                # sub/del : mot juste apres bw[pos] ; ins : mot situe A pos (juste apres le point d'insertion)
                right_idx = pos + 1 if kind != "ins" else pos
                right = bw[right_idx] if right_idx < len(bw) else EOS
                slots[kind][pos] = {"base": bword if kind != "ins" else "", "props": {},
                                     "n_sources": n_src, "n_crnn_sources": len(crnns_i), "left": left, "right": right}
            if oword:
                slots[kind][pos]["props"][source] = oword

        for k in LR.NAMES:
            for pos, kind, bwd, owd in align_slots(bw, cand_texts[k][i].split()):
                add(pos, kind, bwd, owd, k)
        for n in crnns_i:
            if i not in crnn_texts.get(n, {}):
                continue
            for pos, kind, bwd, owd in align_slots(bw, crnn_texts[n][i].split()):
                add(pos, kind, bwd, owd, n)

        truth = {"sub": {}, "del": set(), "ins": {}}
        if ref_texts is not None:
            # UNE SEULE passe qui enregistre aussi les positions ou la base est DEJA CORRECTE (match) -- sans
            # cela, une case "substitution" existant parce qu'UNE AUTRE source propose un mot different aurait
            # systematiquement etiquete "garder le mot de la base" comme FAUX des que la base est correcte,
            # ce qui est le cas le plus frequent. Bogue reel corrige ici, pas une simple amelioration.
            rw = ref_texts[i].split(); a, b = _nw_align(bw, rw); pos = 0
            for x, y in zip(a, b):
                if x == GAP:
                    if y:
                        truth["ins"].setdefault(pos, set()).add(y)
                    continue
                if y == GAP:
                    truth["del"].add(pos); pos += 1; continue
                truth["sub"][pos] = y            # y == x (deja correct) ou different (vraie substitution)
                pos += 1
        lines[i] = {"base_words": bw, "slots": slots, "truth": truth}
    return lines


def _options(kind, slot):
    if kind == "sub":
        return sorted({slot["base"]} | set(slot["props"].values()))   # sorted : order must not depend on PYTHONHASHSEED
    if kind == "del":
        return sorted({slot["base"], ""})
    return sorted({""} | set(slot["props"].values()))          # ins


def _ctc_feats(slot, option):
    row = slot.get("ctc", {}).get(option, [10.0] * len(CTC_ORDER))
    r = np.array(row)
    all_rows = np.array(list(slot.get("ctc", {}).values()) or [row])
    rel = r - all_rows.min(0)
    return list(r) + [float(r.mean()), float(r.min()), float(r.max()), float(rel.mean()), float(rel.max())]


def featurize(kind, slot, option, vocab):
    base = slot["base"]; props = slot["props"]
    n_sources = slot.get("n_sources", len(SOURCE_NAMES))
    n_crnn_src = slot.get("n_crnn_sources", len(CRNNS))
    is_noop = option == base if kind != "ins" else option == ""
    votes = [k for k, w in props.items() if w == option]
    n_vote = len(votes)
    n_vote_vlm = sum(1 for k in votes if k in LR.NAMES)
    n_vote_crnn = sum(1 for k in votes if k not in LR.NAMES)
    n_distinct_props = len(set(props.values()))
    words = option.split() if option.strip() else []
    in_vocab = all(vocab.get(w, 0) > 0 for w in words) if words else False
    min_freq = min((vocab.get(w, 0) for w in words), default=0)
    f = [
        float(is_noop), n_vote / n_sources, n_vote_vlm / max(len(LR.NAMES), 1), n_vote_crnn / max(n_crnn_src, 1),
        n_distinct_props, _nd(option, base), abs(len(option) - len(base)),
        float(in_vocab), np.log1p(min_freq), len(words) - len((base or "").split()),
        float(option.strip() == ""), n_crnn_src / MAX_CRNN_VOTERS,   # richesse de sources CRNN de cette ligne (0.33 ou 1.0)
    ]
    if kind == "sub":
        f += _ctc_feats(slot, option)
    if kind in ("sub", "ins") and WORD_LM is not None:
        f += _lm_feats(WORD_LM, slot, option)
    if USE_AGREE:
        ag = slot.get("agree", {})
        f += [float(np.log1p(ag.get(option, 0))), float(np.log1p(ag.get(base, 0)))]
    return f


def _correct_option(kind, truth, pos, slot):
    """Renvoie l'option correcte a cette case (ou None si aucune option proposee n'est correcte)."""
    if kind == "sub":
        return truth["sub"].get(pos)                          # None si la reference veut une suppression ici
    if kind == "del":
        return "" if pos in truth["del"] else slot["base"]    # toujours determine (match ou sub => garder)
    ins_words = truth["ins"].get(pos, set())
    if not ins_words:
        return ""
    return ins_words                                          # ensemble (plusieurs mots corrects possibles)


def training_rows(lines, vocab, kind):
    X, Y = [], []
    for ld in lines.values():
        for pos, slot in ld["slots"][kind].items():
            t = _correct_option(kind, ld["truth"], pos, slot)
            for opt in _options(kind, slot):
                ok = (opt in t) if isinstance(t, set) else (t is not None and opt == t)
                X.append(featurize(kind, slot, opt, vocab))
                Y.append(1 if ok else 0)
    return np.array(X), np.array(Y)


class Bag:
    """Moyenne des probabilites de plusieurs GBC (graines differentes) : reduit la variance d'un modele entraine sur
    ~1300 exemples. Meme interface predict_proba que GradientBoostingClassifier."""
    def __init__(self, models):
        self.models = models

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models], axis=0)


def train_models(lines, vocab, kinds=KINDS, seed=0, bag=1):
    models = {}
    for kind in kinds:
        X, Y = training_rows(lines, vocab, kind)
        if len(X) == 0 or len(set(Y.tolist())) < 2:
            models[kind] = None; continue
        ms = [GradientBoostingClassifier(n_estimators=80, max_depth=2, learning_rate=0.05, subsample=0.8,
                                          random_state=seed + b).fit(X, Y) for b in range(bag)]
        models[kind] = ms[0] if bag == 1 else Bag(ms)
    return models


CTC_ORDER = list(LR.CRALL)   # ordre FIXE et commun a toutes les lignes -- la longueur du vecteur CTC ne doit
# jamais varier d'une ligne a l'autre (contrainte sklearn) ; les CRNN non utilises sur une ligne donnee (cf.
# ctc_sources_by_line) recoivent la valeur neutre 10.0 a leur emplacement fixe, plutot que d'etre omis.


def attach_ctc_lines(lines, val_logits, ctc_sources_by_line=None):
    """val_logits : {nom_crnn: npz ouvert} (peut n'en contenir que 2 si aucune ligne n'en utilise plus).
    ctc_sources_by_line : {id: [CRNN a utiliser pour la CTC sur cette ligne]}, par defaut WORD_CTC_CRNNS pour
    toutes. Ajoute slot["ctc"][option] (vecteur de longueur FIXE len(CTC_ORDER), cf. CTC_ORDER) pour les
    SUBSTITUTIONS uniquement (pas de fenetre de frames naturelle pour une insertion/suppression)."""
    for i, ld in lines.items():
        active = set(ctc_sources_by_line.get(i, WORD_CTC_CRNNS) if ctc_sources_by_line else WORD_CTC_CRNNS)
        base = " ".join(ld["base_words"])
        spans_by_crnn = {}
        for n in active:
            if n not in val_logits or i not in val_logits[n].files:
                continue
            lp = _LR10.lsm(val_logits[n][i])
            spans_by_crnn[n] = (lp, _word_spans(base, lp, _LR10.VOC[n]))
        for pos, slot in ld["slots"]["sub"].items():
            options = {slot["base"]} | set(slot["props"].values())
            slot["ctc"] = {}
            for opt in options:
                row = []
                for n in CTC_ORDER:
                    if n not in spans_by_crnn:
                        row.append(10.0); continue
                    lp, spans = spans_by_crnn[n]
                    t0, t1 = spans.get(pos, (0, lp.shape[0] - 1))
                    sub = lp[t0:t1 + 1]
                    idl = [_LR10.VOC[n][c] for c in opt if c in _LR10.VOC[n]]
                    row.append(_LR10.ctc_nll(sub, idl) / (len(idl) + 1) if len(sub) > 0 else 10.0)
                slot["ctc"][opt] = row


def _word_spans(base_text, log_probs, voc):
    T = log_probs.shape[0]
    filtered, idx_map = [], {}
    for ci, ch in enumerate(base_text):
        if ch in voc:
            idx_map[ci] = len(filtered); filtered.append(voc[ch])
        else:
            idx_map[ci] = None
    spans_char = None
    if filtered:
        spans_char = ctc_forced_align(log_probs, filtered, blank_idx=0)
    if spans_char is None:
        n = max(len(base_text), 1)
        spans_char = [(int(ci * T / n), max(int(ci * T / n), int((ci + 1) * T / n) - 1)) for ci in range(len(base_text))]
        idx_map = {ci: ci for ci in range(len(base_text))}
    words = {}
    pos = 0; ci = 0
    for w in base_text.split():
        c0 = ci; c1 = ci + len(w)
        frames = [spans_char[idx_map[c]] for c in range(c0, c1) if idx_map.get(c) is not None]
        if frames:
            t0 = max(min(f[0] for f in frames) - PAD_FRAMES, 0)
            t1 = min(max(f[1] for f in frames) + PAD_FRAMES, T - 1)
        else:
            t0, t1 = 0, T - 1
        words[pos] = (t0, t1)
        pos += 1; ci = c1 + 1
    return words


def attach_agreed_counts(all_lines):
    """Consistance inter-lignes SANS etiquettes : compte, sur l'ensemble des lignes fournies (val + test, memes
    statistiques des deux cotes -> pas de decalage de distribution), les mots de la base sur lesquels TOUTES les
    sources s'accordent (aucune case de substitution a cette position). Pour chaque case, slot["agree"][option] =
    nombre d'occurrences accordees AILLEURS (la ligne elle-meme est exclue) du mot (min sur les mots de l'option)."""
    total = Counter(); own = {}
    for i, ld in all_lines.items():
        c = Counter(w for p, w in enumerate(ld["base_words"]) if p not in ld["slots"]["sub"])
        own[i] = c; total.update(c)
    for i, ld in all_lines.items():
        wc = lambda w: total[w] - own[i][w]
        for kind in KINDS:
            for slot in ld["slots"][kind].values():
                slot["agree"] = {o: (min(wc(w) for w in o.split()) if o.strip() else 0) for o in _options(kind, slot)}


def apply_line(ld, models, vocab, margin=0.4, kinds=KINDS):
    """Applique les 3 types de correction en une passe. Ordre d'application (du plus tardif au plus precoce
    dans la ligne, pour que les insertions/suppressions ne decalent pas les positions des cases pas encore
    traitees) : substitutions et suppressions d'abord (memes indices que la base), puis insertions (par position
    decroissante)."""
    words = list(ld["base_words"])
    decisions = []   # (pos, kind, nouvelle_valeur)  applique dans le bon ordre a la fin
    for kind in kinds:
        m = models.get(kind)
        if m is None:
            continue
        for pos, slot in ld["slots"][kind].items():
            options = list(_options(kind, slot))
            feats = np.array([featurize(kind, slot, o, vocab) for o in options])
            proba = m.predict_proba(feats)[:, 1]
            noop = slot["base"] if kind != "ins" else ""
            base_p = proba[options.index(noop)] if noop in options else 0.0
            best_j = int(np.argmax(proba))
            mg = margin[kind] if isinstance(margin, dict) else margin      # per-kind margins allowed (dict) ; float = same for all
            if options[best_j] != noop and proba[best_j] > base_p + mg:
                decisions.append((pos, kind, options[best_j]))
    # substitutions et suppressions (agissent sur l'index existant) : n'importe quel ordre, index stables
    for pos, kind, val in decisions:
        if kind == "sub":
            words[pos] = val
        elif kind == "del":
            words[pos] = None   # marque pour suppression, filtre a la fin
    # insertions : du plus grand index au plus petit pour ne pas decaler les positions encore a traiter
    for pos, kind, val in sorted([d for d in decisions if d[1] == "ins"], key=lambda d: -d[0]):
        words.insert(pos, val)
    return " ".join(w for w in words if w is not None)
