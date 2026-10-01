"""Validation LOCALE (CPU, sans modele ni GPU) de la logique GRPO avant tout lancement Kaggle --
meme discipline que pour l'augmentation d'image et l'analyse TTA-temperature cette session :
verifier avec des donnees factices, pas seulement relire le code.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from grpo import (reward_from_text, group_advantages, sequence_logprobs,
                   grpo_policy_loss, kl_penalty, grpo_loss, build_labels_from_generated)

FAILURES = []


def check(name, cond):
    status = "OK" if cond else "ECHEC"
    print(f"  [{status}] {name}")
    if not cond:
        FAILURES.append(name)


print("--- reward_from_text ---")
check("transcription parfaite -> recompense 0.0",
      reward_from_text("hello world", "hello world") == 0.0)
check("transcription totalement fausse -> recompense tres negative",
      reward_from_text("xyz", "hello world") < -0.5)
r_typo = reward_from_text("helo world", "hello world")
# "helo"/"hello" ne coute que 1/11 en CER mais CASSE UN MOT ENTIER sur 2 en WER (0.5) : la
# recompense (-0.295) est bien plus negative qu'une intuition "petite typo" ne le suggere -- et
# c'est EXACTEMENT le desequilibre CER/WER qui motive GRPO. Borne large, pas resserree a tort.
check("une petite typo -> recompense negative mais moins que 'tout faux'",
      -0.5 < r_typo < 0)

print("\n--- group_advantages : cas degeneres ---")
check("G=1 -> zeros (pas de signal relatif possible)",
      torch.equal(group_advantages(torch.tensor([-0.3])), torch.zeros(1)))
check("toutes recompenses identiques -> zeros (pas de division par ~0 qui explose)",
      torch.allclose(group_advantages(torch.tensor([-0.1, -0.1, -0.1, -0.1])), torch.zeros(4)))

print("\n--- group_advantages : cas normal ---")
rewards = torch.tensor([0.0, -0.1, -0.5, -0.05])  # une parfaite, trois avec erreurs croissantes
adv = group_advantages(rewards)
check("la meilleure recompense recoit l'avantage le plus eleve",
      adv[0] == adv.max())
check("la pire recompense recoit l'avantage le plus bas",
      adv[2] == adv.min())
check("la moyenne des avantages est ~0 (normalisation centree)",
      abs(adv.mean().item()) < 1e-5)

print("\n--- sequence_logprobs : masquage ---")
torch.manual_seed(0)
G, T, V = 3, 5, 10
logits = torch.randn(G, T, V, requires_grad=True)
labels = torch.full((G, T), -100)
labels[:, 2:4] = torch.tensor([[1, 2], [3, 4], [5, 6]])  # 2 tokens "generes" par sequence, le reste masque
logp, mask = sequence_logprobs(logits, labels)
check("le masque est True exactement aux positions non -100",
      torch.equal(mask, labels != -100))
check("les positions masquees ont bien une log-prob mise a 0",
      torch.all(logp[~mask] == 0))
check("les positions valides ont une log-prob non-nulle (generiquement)",
      torch.all(logp[mask] != 0))

print("\n--- grpo_policy_loss ---")
adv_test = torch.tensor([1.0, -1.0, 0.5])
p_loss = grpo_policy_loss(logp, mask, adv_test)
check("la perte est un scalaire fini", torch.isfinite(p_loss) and p_loss.dim() == 0)
p_loss.backward()
check("le gradient remonte jusqu'aux logits (le module est bien differentiable)",
      logits.grad is not None and torch.any(logits.grad != 0))

print("\n--- kl_penalty ---")
policy_logp2, mask2 = sequence_logprobs(torch.randn(G, T, V), labels)
kl_same = kl_penalty(policy_logp2, policy_logp2.clone(), mask2)
check("KL(policy, policy) == 0 (meme distribution -> divergence nulle)",
      abs(kl_same.item()) < 1e-6)
ref_logp2, _ = sequence_logprobs(torch.randn(G, T, V) * 3, labels)  # distribution differente
kl_diff = kl_penalty(policy_logp2, ref_logp2, mask2)
check("KL(policy, reference differente) > 0", kl_diff.item() > 0)
check("l'estimateur k3 est toujours positif ou nul (propriete garantie par construction)",
      kl_diff.item() >= -1e-6)

print("\n--- grpo_loss (assemblage complet) ---")
policy_logits = torch.randn(G, T, V, requires_grad=True)
ref_logits = torch.randn(G, T, V)  # simule un forward SANS grad (pas de requires_grad)
rewards_g = torch.tensor([0.0, -0.3, -0.1])
total, info = grpo_loss(policy_logits, ref_logits, labels, rewards_g, kl_coef=0.04)
check("la perte totale est finie", torch.isfinite(total))
check("le dict d'info contient les 3 composantes attendues",
      set(info) == {"policy_loss", "kl", "advantages"})
total.backward()
check("le gradient de bout en bout atteint policy_logits",
      policy_logits.grad is not None and torch.any(policy_logits.grad != 0))

print("\n--- coherence : reference figee ne doit PAS accumuler de gradient ---")
policy_logits2 = torch.randn(G, T, V, requires_grad=True)
ref_logits2 = torch.randn(G, T, V, requires_grad=True)  # simule un oubli de detach() cote appelant
total2, _ = grpo_loss(policy_logits2, ref_logits2, labels, rewards_g)
total2.backward()
check("meme si l'appelant oublie de couper le graphe de la reference, "
      "kl_penalty() protege via .detach() interne (ref_logits2.grad reste None)",
      ref_logits2.grad is None)

print("\n--- build_labels_from_generated ---")
PAD, EOS, PROMPT_LEN = 0, 99, 3
# 3 sequences generees, longueurs de contenu reel differentes apres le prompt (positions 0..2) :
#   g0 : 2 tokens reels + EOS + 2 tokens de padding (0)
#   g1 : 4 tokens reels + EOS, pas de padding (remplit exactement T)
#   g2 : jamais d'EOS -- a rempli tout MAX_NEW_TOKENS (cas limite reel : troncature par longueur)
gen_ids = torch.tensor([
    [7, 7, 7,  10, 11, EOS, PAD, PAD],
    [7, 7, 7,  10, 11, 12, 13, EOS],
    [7, 7, 7,  10, 11, 12, 13, 14],
])
labels = build_labels_from_generated(gen_ids, prompt_len=PROMPT_LEN, pad_token_id=PAD, eos_token_id=EOS)

check("le prompt est masque sur toutes les lignes du groupe",
      torch.all(labels[:, :PROMPT_LEN] == -100))
check("g0 : le token EOS reste actif (labels != -100 a sa position)",
      labels[0, 5].item() == EOS)
check("g0 : le padding APRES EOS est masque",
      torch.all(labels[0, 6:] == -100))
check("g1 : aucun padding a masquer (EOS pile au dernier token) -> tout reste actif",
      torch.all(labels[1, PROMPT_LEN:] != -100))
check("g2 : pas d'EOS du tout -> rien de masque au-dela du prompt (troncature par longueur geree)",
      torch.all(labels[2, PROMPT_LEN:] != -100))

# Cas pad_token_id == eos_token_id (frequent chez Qwen/GPT) : ne doit couper qu'A LA PREMIERE
# occurrence, jamais avant, meme si le token de padding a la MEME valeur que EOS.
gen_ids2 = torch.tensor([[7, 7, 7, 10, 11, 5, 5, 5]])
labels2 = build_labels_from_generated(gen_ids2, prompt_len=3, pad_token_id=5, eos_token_id=5)
check("pad_token_id == eos_token_id : le PREMIER token 5 (l'EOS reel) reste actif",
      labels2[0, 5].item() == 5)
check("pad_token_id == eos_token_id : les 5 SUIVANTS (vrai padding) sont masques",
      torch.all(labels2[0, 6:] == -100))

print(f"\n{'TOUT OK' if not FAILURES else f'{len(FAILURES)} ECHEC(S) : ' + ', '.join(FAILURES)}")
sys.exit(1 if FAILURES else 0)
