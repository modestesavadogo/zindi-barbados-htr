# Checklist avant tout lancement GPU (entraînement)

Créée le 2026-09-23 après l'incident SmolVLM2 (modèle chargé en `bfloat16` sur un GPU T4 qui n'a pas
d'accélération matérielle pour ce format → 7,42 h/époque mesurées au lieu de ~0,7-0,8 h). Rien n'a été
supposé pour SmolVLM2 sur les points habituels (licence, tokenizer, format d'image) mais **le matériel
n'a pas été vérifié**. Cette checklist existe pour que ça ne se reproduise plus, sur aucun script.

Chaque point doit être **vérifié empiriquement** (commande exécutée, sortie lue), jamais supposé par
analogie avec un autre modèle.

## 1. Matériel (le point qui a manqué)
- [ ] Quel GPU exactement (`torch.cuda.get_device_name()`, `get_device_capability()`) ? Kaggle T4 = Turing,
      capacité de calcul **7.5**.
- [ ] **bfloat16 exige capacité de calcul ≥ 8.0 (Ampere ou plus récent)** pour une accélération matérielle.
      Sur un T4 (7.5), bf16 tourne mais sans les tensor cores dédiés → ralentissement massif (~10x observé).
      **Sur T4 : toujours `torch.float16`, jamais `torch.bfloat16`.**
- [ ] `attn_implementation` fixé explicitement (`"sdpa"` partout dans ce projet) plutôt que laissé par défaut.
- [ ] Mémoire : smoke-test sur quelques exemples réels AVANT le vrai entraînement, lire `torch.cuda.max_memory_allocated()`.

## 2. Débit réel (jamais estimé par analogie)
- [ ] Smoke-test sur ≥ 10-20 exemples RÉELS (pas synthétiques) : mesurer s/ligne, projeter en h/époque.
- [ ] Si le débit projeté est incohérent avec un modèle de taille comparable déjà testé dans ce projet
      (facteur > 2-3x plus lent), **s'arrêter et comprendre pourquoi avant de lancer** — ne jamais lancer
      "pour voir".
- [ ] Le budget de temps (`MAX_TRAIN_H`) doit être vérifié **à l'intérieur** de la boucle d'entraînement
      (à chaque pas ou toutes les N lignes), pas seulement après chaque époque complète — une seule époque
      peut dépasser la limite de session (12 h sur Kaggle) si le débit est mal estimé.

## 3. Licence (déjà rigoureux, à garder ainsi)
- [ ] Licence vérifiée via `huggingface_hub.model_info(...).card_data["license"]`, jamais via un résumé de
      recherche web seul.
- [ ] Si le modèle a un "backbone" (vision + LLM séparés), vérifier la licence du backbone lui-même en plus
      de celle du wrapper (cas InternVL3 : wrapper MIT mais mention "licence Qwen" pour le backbone —
      écarté par prudence même si le backbone exact s'est avéré Apache).
- [ ] Toute mention d'un tiers (Qwen, Llama, Gemma...) dans la fiche = signal d'alerte à éclaircir avant de
      lancer, même si le tag principal semble permissif.

## 4. Tokenizer et données
- [ ] Aller-retour texte → jetons → texte EXACT sur les 4098 cibles d'entraînement (aucune perte).
- [ ] Aucun caractère de nos cibles absent du vocabulaire (`unk_token`).
- [ ] Longueur en jetons (moyenne, p99, max) mesurée, comparée à `MAXLEN`/`max_new_tokens` choisis.

## 5. Image
- [ ] Comportement RÉEL du processeur d'image vérifié sur une image au ratio proche du nôtre (~16:1) :
      écrase-t-il en carré, ou découpe-t-il en tuiles / garde-t-il le ratio ? (Le piège trouvé sur InternVL3 :
      carré par défaut, sauf activation explicite `crop_to_patches=True`.)

## 6. Gabarit d'entraînement (masquage des étiquettes)
- [ ] Le texte complet (invite + cible) commence EXACTEMENT par le texte de l'invite seule (assertion dans
      le code, pas une supposition) → le masquage par préfixe est valide.
- [ ] `forward()` du modèle accepte bien `labels` directement (vérifier la signature localement avant
      d'écrire le notebook, comme fait pour InternVL/SmolVLM).

## 7. Points déjà audités et écartés (ne pas re-vérifier à chaque fois, mais savoir pourquoi)
- `gradient_checkpointing_enable()` + LoRA sans `enable_input_require_grads()` : **non un problème** avec
  `use_reentrant=False` (défaut de transformers récent) — vérifié en lisant le code source de
  `PreTrainedModel.gradient_checkpointing_enable`, pas supposé. Confirmé aussi empiriquement par les courbes
  de perte décroissantes de TOUS nos runs.
- Conflit `peft`/`torchao` sur l'image Kaggle : désinstaller `torchao` après l'installation des paquets,
  dans TOUS les scripts qui utilisent `peft.get_peft_model`.

## Audit rétroactif fait le 2026-09-23
- `build_qwen_lineage_notebooks.py` : float16 + sdpa explicites. OK.
- `build_qwen7b_finetune_notebook.py` : float16 (4-bit NF4) + sdpa explicites. OK.
- `build_multicentury_finetune.py` : fp32 (fine-tuning complet, pas de LoRA — choix voulu, pas de bf16). OK.
- `build_smolvlm2_finetune.py` : bf16 → **corrigé en float16** ; `attn_implementation="sdpa"` ajouté (absent
  avant, non explicite) ; garde-fou de durée déplacé à l'intérieur de la boucle d'époque (absent avant).
