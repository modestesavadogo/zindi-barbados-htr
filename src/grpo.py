"""GRPO (Group Relative Policy Optimization) pour le fine-tuning Qwen2.5-VL sur la metrique
reelle de la competition (0.5*CER + 0.5*WER), au lieu de la cross-entropy token-par-token
utilisee par le SFT.

Pourquoi c'est PLUS SIMPLE ici que dans le RLHF classique : on a la transcription verite-terrain
pour chaque exemple d'entrainement, donc la recompense est CALCULEE DIRECTEMENT (edit distance
contre la reference), pas apprise via un modele de recompense bruite. C'est exactement le levier
identifie comme le plus fort pour le probleme de WER de cette session : la cross-entropy penalise
une lettre confondue et un mot entier casse de la MEME facon, alors que la metrique reelle, non.

Decisions d'architecture (chacune motivee par une contrainte deja rencontree cette session) :

1. PAS de modele de recompense : reward(pred) = -(0.5*CER(pred,ref) + 0.5*WER(pred,ref)),
   calcule en CPU pur via les fonctions deja eprouvees de metrics.py.

2. Recompense GROUPE-RELATIVE (coeur de GRPO) : pour G completions echantillonnees sur le MEME
   exemple, avantage_i = (reward_i - moyenne(rewards)) / (ecart_type(rewards) + eps). Elimine le
   besoin d'un critique/fonction de valeur (contrairement a PPO classique) -- economie de memoire
   cruciale sur un P100 16GB.

3. Echantillonnage de groupe : REUTILISE tel quel le mecanisme deja valide et mesure cette
   session (notebooks/qwen_tta_temp) -- `num_return_sequences=G` avec `do_sample=True` partage
   l'encodage vision (verifie empiriquement : cout batch ~0.40x le cout de G appels separes).
   Le meme micro-benchmark avait aussi montre qu'a T=0.7 la diversite est FAIBLE sur les lignes
   faciles (58.5% de doublons) -- GRPO n'a pas ce probleme de la meme facon : meme des
   completions bruitees/mauvaises sont un signal utile (avantage negatif = "ne fais pas ca"),
   contrairement au vote positionnel ou une mauvaise hypothese pollue le resultat final.

4. Terme KL via adaptateurs LoRA MULTIPLES sur le MEME modele de base, plutot qu'une copie
   figee complete du modele (qui doublerait la VRAM -- risque deja identifie et evite ici) :
   peft permet de charger l'adaptateur round-6 sous deux noms ("policy", trainable, qui evolue ;
   "reference", gele, jamais mis a jour) et de basculer entre les deux via `model.set_adapter()`
   avant chaque forward, sans dupliquer les poids de base (~7.5 Go pour rien).

5. PAS de ratio d'importance / clipping PPO dans cette premiere version : un seul pas de
   gradient par lot de completions fraichement echantillonnees (ratio policy/policy = 1 par
   construction), donc le clipping n'a aucun effet ici -- ajoute inutilement une source de bug
   pour zero benefice tant qu'on ne reutilise pas le meme lot sur plusieurs epochs. A ajouter
   seulement si l'efficacite d'echantillonnage devient le facteur limitant.

Toutes les fonctions ci-dessous sont pures (tenseurs/texte en entree, tenseur scalaire ou
tableau en sortie) et testables sur CPU sans GPU ni modele -- voir tests/test_grpo.py.
"""
from __future__ import annotations

import torch

from metrics import cer, wer


def reward_from_text(pred: str, ref: str) -> float:
    """Recompense = -(0.5*CER + 0.5*WER), la metrique officielle inversee en signe.

    Un score de 0.0 = transcription parfaite ; plus negatif = plus d'erreurs. Pas de
    normalisation ou de mise a l'echelle supplementaire : l'avantage groupe-relatif (ci-dessous)
    s'en charge deja.
    """
    return -(0.5 * cer(pred, ref) + 0.5 * wer(pred, ref))


def group_advantages(rewards: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Avantage groupe-relatif : (r - moyenne) / (ecart-type + eps), coeur de GRPO.

    `rewards` : tenseur 1D de longueur G (une recompense par completion du groupe).

    Deux cas degeneres geres explicitement plutot que de laisser une division par un ecart-type
    quasi nul produire un avantage enorme et instable :
    - G <= 1 : aucun signal RELATIF possible (rien a comparer) -> zeros.
    - toutes les recompenses identiques (ecart-type ~0, ex. les G completions sont toutes
      parfaites ou toutes identiques) -> zeros plutot qu'une division qui amplifierait du bruit
      numerique en un avantage arbitrairement grand.
    """
    if rewards.numel() <= 1:
        return torch.zeros_like(rewards)
    std = rewards.std(unbiased=False)
    if std < eps:
        return torch.zeros_like(rewards)
    return (rewards - rewards.mean()) / (std + eps)


def sequence_logprobs(logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -100
                       ) -> torch.Tensor:
    """Log-probabilite de chaque token cible sous les logits donnes, masquee a `ignore_index`.

    `logits` : (G, T, V) -- sortie du modele en mode teacher-forcing (memes sequences generees,
    repassees en forward AVEC gradient pour le policy, SANS pour la reference).
    `labels` : (G, T) -- ids des tokens cibles, -100 aux positions hors du texte genere (prompt,
    padding) -- MEME convention que `labels[:prompt_len] = -100` deja utilisee dans le SFT
    (encode_example), reprise ici a l'identique plutot que d'inventer un autre encodage.

    Retourne (G, T) : log-prob par position, 0.0 aux positions masquees (n'apparaissent dans
    aucune moyenne en aval car `mask` doit toujours etre applique en plus, jamais suppose).
    """
    mask = labels != ignore_index
    safe_labels = labels.clamp(min=0)  # evite un index -100 invalide dans gather
    # cast fp32 : le modele tourne en fp16 (contrainte Pascal/P100), mais log_softmax en fp16
    # perd en precision (voire produit -inf sur des logits tres negatifs) -- pratique standard
    # en RL sur LLM de calculer les log-probs en fp32 meme quand le forward est en fp16.
    logp = torch.log_softmax(logits.float(), dim=-1)
    token_logp = logp.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    return token_logp * mask, mask


def grpo_policy_loss(policy_logp: torch.Tensor, mask: torch.Tensor, advantages: torch.Tensor
                      ) -> torch.Tensor:
    """Perte de policy gradient ponderee par l'avantage groupe-relatif.

    `policy_logp`, `mask` : (G, T) -- sortie de `sequence_logprobs` pour le modele EN COURS
    D'ENTRAINEMENT (adaptateur "policy").
    `advantages` : (G,) -- un scalaire par completion, broadcast sur ses tokens.

    loss = -moyenne_ponderee_par_token( avantage_i * logp_token ), moyenne sur les tokens
    VALIDES uniquement (le masque exclut prompt et padding du denominateur, pas seulement du
    numerateur -- sinon une sequence plus longue ou plus courte biaiserait la moyenne globale).
    """
    n_valid = mask.sum().clamp(min=1)
    weighted = advantages.unsqueeze(-1) * policy_logp  # (G, T), deja mis a 0 hors masque
    return -weighted.sum() / n_valid


def kl_penalty(policy_logp: torch.Tensor, ref_logp: torch.Tensor, mask: torch.Tensor
               ) -> torch.Tensor:
    """Estimateur k3 (Schulman) de la KL(policy || reference) : exp(d) - d - 1 avec
    d = ref_logp - policy_logp, moyenne sur les tokens valides.

    Choisi plutot que l'estimateur naif (policy_logp - ref_logp) car TOUJOURS >= 0 (nul ssi
    policy == reference) et a variance plus faible -- c'est l'estimateur utilise dans
    l'implementation de reference GRPO/DeepSeekMath, repris ici plutot qu'invente.
    """
    n_valid = mask.sum().clamp(min=1)
    d = (ref_logp - policy_logp) * mask
    kl = torch.exp(d) - d - 1.0
    return (kl * mask).sum() / n_valid


def build_labels_from_generated(gen_ids: torch.Tensor, prompt_len: int, pad_token_id: int,
                                 eos_token_id: int, ignore_index: int = -100) -> torch.Tensor:
    """Construit le tenseur `labels` (G, T) a partir des sequences generees par `model.generate`.

    `generate()` avec `num_return_sequences=G` renvoie un batch PADDE a la longueur de la
    completion la plus longue du groupe -- chaque sequence plus courte a du `pad_token_id`
    apres son propre token de fin. Masquer correctement CE padding (specifique a chaque ligne
    du groupe, pas une longueur commune) est une source classique de bug en RL sur LLM : masquer
    trop peu compte du bruit de padding comme "genere" (le modele apprendrait a repeter le
    pad_token) ; masquer trop (ex. couper avant le token de fin) empecherait le modele
    d'apprendre QUAND s'arreter, ce qui est un comportement qu'on veut aussi renforcer/penaliser.

    Regle retenue : le prompt est masque (comme en SFT), le token de fin de sequence (EOS) est
    INCLUS dans les positions actives (on veut recompenser/penaliser le moment de l'arret), tout
    ce qui suit (le padding pur) est masque.

    Cas particulier gere explicitement : si `pad_token_id == eos_token_id` (frequent chez les
    tokenizers Qwen/GPT), `torch.eq` renvoie un match des le premier token EOS reel autant que
    sur du padding ulterieur -- on ne coupe donc bien qu'A LA PREMIERE occurrence apres le
    prompt, jamais avant.
    """
    G, T = gen_ids.shape
    labels = gen_ids.clone()
    labels[:, :prompt_len] = ignore_index

    for g in range(G):
        # cherche la PREMIERE occurrence d'EOS strictement apres le prompt
        tail = gen_ids[g, prompt_len:]
        eos_positions = (tail == eos_token_id).nonzero(as_tuple=True)[0]
        if len(eos_positions) == 0:
            continue  # la sequence a rempli tout MAX_NEW_TOKENS sans EOS -- rien a masquer de plus
        first_eos = prompt_len + eos_positions[0].item()
        # masque tout APRES le token EOS (celui-ci reste actif, cf. docstring)
        if first_eos + 1 < T:
            labels[g, first_eos + 1:] = ignore_index
    return labels


def grpo_loss(policy_logits: torch.Tensor, ref_logits: torch.Tensor, labels: torch.Tensor,
              rewards: torch.Tensor, kl_coef: float = 0.04):
    """Assemble la perte totale pour UN groupe de G completions d'un meme exemple.

    Retourne (loss_totale, dict de composantes pour logging : policy_loss, kl, avantages).
    `ref_logits` est suppose calcule SANS gradient (torch.no_grad() cote appelant, via
    l'adaptateur "reference" gele) -- ce module ne l'impose pas lui-meme pour rester pur/testable,
    mais l'appelant DOIT le garantir sous peine de retropropager aussi a travers la reference.
    """
    policy_logp, mask = sequence_logprobs(policy_logits, labels)
    ref_logp, mask_ref = sequence_logprobs(ref_logits, labels)
    assert torch.equal(mask, mask_ref), "policy et reference doivent masquer les memes positions"

    advantages = group_advantages(rewards)
    p_loss = grpo_policy_loss(policy_logp, mask, advantages)
    kl = kl_penalty(policy_logp, ref_logp.detach(), mask)
    total = p_loss + kl_coef * kl
    return total, {"policy_loss": p_loss.item(), "kl": kl.item(),
                   "advantages": advantages.detach().tolist()}
