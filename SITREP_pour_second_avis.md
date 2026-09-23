# Point de situation — Zindi "R.O.A.D. Barbados Historic Handwriting Challenge"

Document autonome destiné à être partagé avec un autre LLM pour obtenir un second avis. Aucun
contexte préalable n'est supposé.

## Le problème

Compétition Zindi de transcription de documents manuscrits juridiques anglais du 17e-18e siècle
(écriture "secretary hand"), au niveau de la ligne (une image = une ligne de texte à transcrire).
Prix 25 000$, clôture 2026-10-04.

**Métrique** : `score = 1 - (0.5*CER + 0.5*WER)`, CER et WER micro-moyennés sur tout le corpus
(pas moyenne des scores par ligne). Leaderboard : rang 1 = 0.9325, rang 20 = 0.9278.

**Score actuel (meilleure soumission confirmée) : 0.898340.** Écart au rang 20 : ~0.030
(~30% de réduction d'erreur nécessaire).

**Règles pertinentes** : seules les données fournies par la compétition sont utilisables comme
données d'entraînement ; les modèles pré-entraînés sont autorisés s'ils sont ouvertement
disponibles (donc pas de modèle tiers visiblement fine-tuné sur les données de la compétition
elle-même par un autre concurrent).

## Architecture qui produit le score actuel

**Vote positionnel (ROVER-style) entre 4 modèles** :
- 3 CRNN (CNN + BiLSTM + CTC) entraînés indépendamment, décodés par beam search + fusion
  shallow avec un modèle de langage n-gram caractère (ordre 6, backoff stupide 0.7)
- 1 Qwen2.5-VL-3B-Instruct fine-tuné en LoRA (r=16, alpha=32, tour vision gelée, 37M/3.79B
  paramètres entraînables ≈ 0.98%), décodé en beam search (num_beams=4, length_penalty=0.8)
- Vote par alignement de Needleman-Wunsch progressif + tally de votes par colonne (position),
  poids [1, 1, 1, 2.5] (CRNN, CRNN, CRNN, Qwen)

**Progression des scores validés** :
| Etape | Score public |
|---|---|
| CRNN seul + TTA | 0.880955 |
| + vote à 3 CRNN | 0.885189 |
| + Qwen (poids 2.5) | **0.898340** (référence actuelle) |

**Diagnostic structurel central** : sur un beam de 24 hypothèses, l'oracle (meilleure hypothèse
choisie a posteriori parmi les 24) plafonne à un score public estimé ≈0.907 — **sous la cible
du rang 20 même avec un décodeur parfait**. Dans ~65% des cas, la bonne réponse n'est dans
aucune des 24 hypothèses. Conclusion : le décodage est plafonné, tout gain restant doit venir
du niveau perception/représentation du modèle, pas du décodage.

**Anomalie WER/CER** : le CER (5.3%) bat le SOTA publié (7.07%), mais le WER (18.5%) donne un
ratio WER/CER de 3.5 contre ~1.75 dans la littérature. Diagnostic : la cross-entropy
d'entraînement pénalise une lettre confondue et un mot entier cassé de la même façon
token-par-token, alors que le WER, lui, ne les traite pas pareil (un caractère faux dans un mot
casse TOUT le mot en WER). C'est le levier théorique qui a motivé la tentative GRPO ci-dessous.

## Pistes essayées et fermées (négatif ou non significatif)

- **Restauration de casse** (5 tentatives : heuristique fréquence, position, LM circulaire,
  combinaison, classifieur entraîné à 92% CV accuracy) — toutes négatives. Diagnostic final :
  le modèle a déjà raison sur >90% des casses ; un correcteur indépendant, même bon, appliqué
  en aveugle sur tous les mots (pas seulement les incertains) casse plus qu'il ne répare.
- **Vote élargi à 7 votants (v8/v9/v10 CRNN en plus)** — gain apparent +0.3%, mais bootstrap
  (n=2000) donne IC95% [-0.0049, +0.0057], P(pas de gain)=0.472 → non significatif.
- **Vote pondéré par confiance** (poids = score de beam normalisé) — même verdict, non
  significatif au bootstrap.
- **TTA Qwen par échantillonnage à température** (T=0.7, k=4, vote à poids égaux avec le
  beam) — négatif net (+9.5% pire). 58.5% des échantillons identiques au beam (peu de
  diversité sur les lignes faciles), et sur les lignes difficiles le sampling hallucine plutôt
  qu'il ne diversifie utilement.
- **Augmentation d'image Qwen** (rotation/cisaillement légers, protégeant les images déjà
  dégradées via un score combiné contraste+netteté) — un round a échoué silencieusement
  (bug : `import cv2` local à une fonction au lieu du niveau module, faisant planter
  l'augmentation sur 3621/3621 images sans crash visible pendant 1h de GPU) ; corrigé, relancé,
  résultat toujours négatif (quick_val_CER 0.0606 contre best 0.0526).
- **StackMix en résolution native pour Qwen** — prémisse invalidée : la hauteur native médiane
  des lignes (66px) est *plus basse* que les 96px déjà utilisés par le CRNN, donc "repasser en
  natif" n'apporterait aucun détail supplémentaire pour la moitié du corpus. Piste non
  poursuivie sous cette forme.

## GRPO — l'échec principal à analyser

### Motivation

Optimiser directement `0.5*CER + 0.5*WER` (calculée exactement contre la vérité-terrain, pas
un modèle de récompense appris) au lieu de la cross-entropy token-par-token du SFT, pour
attaquer directement l'anomalie WER/CER décrite plus haut.

### Architecture implémentée

- Récompense = `-(0.5*CER(pred,ref) + 0.5*WER(pred,ref))`, calculée en CPU pur.
- Avantage groupe-relatif : pour G=4 complétions échantillonnées sur le même exemple,
  `avantage_i = (reward_i - moyenne) / (ecart_type + eps)`. Cas dégénérés (G≤1, écart-type
  quasi nul) → avantage nul plutôt qu'une division qui explose.
- Génération de groupe via `num_return_sequences=4, do_sample=True` (partage l'encodage
  vision — vérifié empiriquement : coût d'un appel groupé ≈0.40x le coût de 4 appels séparés).
- Terme KL contre une politique de référence, implémenté via **deux adaptateurs LoRA nommés
  sur le même modèle de base** ("reference" figée au checkpoint SFT round-6, "policy"
  entraînable) — évite de dupliquer les 7.5 Go de poids de base. Basculé via `set_adapter()`.
  Estimateur KL k3 (Schulman) : `exp(ref-policy) - (ref-policy) - 1`, toujours ≥0.
- Pas de ratio d'importance / clipping PPO (un seul pas de gradient par lot frais, ratio=1 par
  construction).
- LR = 2e-6 (choisi délibérément très bas — la policy part d'un SFT déjà convergent).
- KL_COEF = 0.04 (valeur par défaut standard GRPO/DeepSeekMath, non réglée finement).
- Toute la logique mathématique validée par 28 tests unitaires locaux (CPU, sans GPU ni modèle)
  avant tout lancement — masquage des séquences générées (y compris le cas
  `pad_token_id == eos_token_id`, fréquent chez Qwen), gradient de bout en bout, protection
  contre l'oubli de `.detach()` sur la référence.

### Bugs rencontrés et corrigés (dans l'ordre)

1. **Résolution de chemin de checkpoint erronée** (`os.path.dirname()` appliqué en trop),
   trouvé par simulation locale avant lancement — corrigé sans coût GPU.
2. **OOM immédiat au premier vrai lancement** (P100, Pascal) : `gradient_checkpointing_enable()`
   actif alors que le code bascule d'adaptateur ("policy"→"reference") entre les deux forwards
   d'un même pas — le recalcul du checkpointing pendant le backward aurait relu le mauvais
   adaptateur, corrompant silencieusement le gradient. Corrigé par réordonnancement (référence
   évaluée EN PREMIER, policy EN DERNIER, plus aucune bascule après) permettant de réactiver le
   checkpointing en sécurité.
3. **OOM sur les images de grande résolution** (25% du corpus fait >245px de haut contre une
   médiane de 66px) même après correction — répondu par une bascule matérielle **Pascal (P100)
   → Turing (T4)** : Pascal n'a pas de Flash-Attention ni de backend d'attention
   mémoire-efficace (bloqué sur le backend MATH, coût quadratique en longueur de séquence).
4. **Bug de logique dans le plafond de durée** : la condition d'arrêt comparait *le temps
   projeté pour finir tout le corpus* au plafond configuré, pas *le temps réellement écoulé*.
   Comme finir les 3621 exemples prenait ~8.8h quel que soit le plafond choisi (3h ou 5.5h), la
   boucle s'arrêtait systématiquement après seulement 40 exemples / 5 pas d'optimiseur — **deux
   lancements complets (3h et 5.5h configurées) n'ont en réalité jamais dépassé ce point avant
   correction**. Corrigé : condition changée pour `temps_ecoule > plafond`.
5. **OOM résiduels récurrents (~1.1% des exemples)**, diagnostiqués comme de la fragmentation
   de l'allocateur CUDA (mémoire utilisée oscillant entre 13.3 et 14.17 Go sur 14.56 Go
   disponibles, pas de progression monotone) plutôt qu'un manque de mémoire pur — corrigé pour
   les runs suivants via `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

### Résultats réels obtenus

**Round 1** (40 exemples, 5 pas d'optimiseur — avant la découverte du bug #4) :
- Validation complète (475 échantillons, protocole identique à toutes les comparaisons de la
  session) : CER 0.0549, WER 0.1733, **final 0.1141** contre référence round-6 à 0.1128 →
  **+1.2% PIRE**.
- Un signal interne calculé sur un sous-échantillon fixe de 150 exemples pendant
  l'entraînement avait suggéré -3.8% (amélioration) — **trompeur**, ne survit pas à la
  validation complète.

**Round 2** (2557 exemples, 319 pas d'optimiseur, sur 5.5h réelles, après correction du
bug #4 — premier vrai test à l'échelle prévue) :
- Validation complète (475 échantillons) : CER 0.0544, WER 0.1733, **final 0.1138** contre
  0.1128 → **+0.9% PIRE**. Quasi identique au round 1 malgré 64x plus d'entraînement.
- Même signal interne trompeur sur le même sous-échantillon fixe de 150 (-4.3% suggéré,
  toujours faux). Confirmé que ce biais n'est pas du bruit aléatoire par round mais un biais
  systématique de CE sous-ensemble précis (`random_state=0` fixe, même 150 exemples les deux
  fois).
- **Diagnostic supplémentaire** : le checkpoint round-2 ("policy") et la référence round-6
  ("reference") ont été évalués TOUS LES DEUX sous échantillonnage (température=1.0, même
  régime que l'entraînement, k=4 par exemple), pour trancher entre deux hypothèses :
  - *Hypothèse A* : le déplacement de policy est réel mais ne profite pas au décodage beam
    (déterministe) utilisé à l'évaluation.
  - *Hypothèse B* : le déplacement est mauvais dans l'absolu.
  - **Résultat** : reference et policy sont statistiquement indiscernables même sous
    échantillonnage — récompense moyenne -0.1387 (reference) vs -0.1388 (policy), IC95%
    bootstrap (n=2000) du delta = [-0.0041, +0.0037], P(policy pas meilleure)=0.544. **Ni
    l'hypothèse A ni B ne se confirme : aucun déplacement mesurable n'a eu lieu**, dans un
    sens ou l'autre, même dans le régime d'entraînement natif.
- **Confirmation terrain** : soumission solo du checkpoint round-2 sur Test.csv (1374 lignes,
  décodage beam=4 identique au protocole de production) → **score Zindi réel : 0.877729**,
  nettement sous le meilleur score (0.898340), cohérent avec la validation interne.

### Interprétation retenue

Le diagnostic sampling-vs-sampling suggère que **LR=2e-6 combiné à 319 pas d'optimiseur (sur
37M de paramètres LoRA entraînables) n'a simplement pas suffi à déplacer la politique de façon
détectable** — ni en bien, ni en mal. Ce n'est pas une réfutation du principe GRPO pour cette
tâche, mais une configuration trop prudente pour produire un effet mesurable dans le temps de
calcul investi (~7h GPU cumulées sur les deux rounds + diagnostics + évaluations).

### Coût total de la piste GRPO

Environ 7-8h de quota GPU (sur les 30h/semaine disponibles), pour un résultat net nul/négatif
et confirmé.

## Questions ouvertes pour un second avis

1. La conclusion "LR trop bas, pas assez de pas" est-elle la lecture la plus probable de ces
   données, ou existe-t-il une explication alternative (ex. reward mal calibrée, un problème
   structurel avec l'usage du KL, la taille du groupe G=4 insuffisante pour un signal
   d'avantage utile, etc.) qui n'a pas été envisagée ?
2. Si l'hypothèse "LR trop bas" est retenue, quelle stratégie de relance serait la plus sûre
   compte tenu du risque de dérive (LR plus élevé ? plus de pas au même LR ? scheduler ?
   réduire le coefficient KL en parallèle ?) — et est-ce un pari raisonnable compte tenu du
   temps restant (~3 semaines, ~17h de quota GPU/semaine) ?
3. Le decodage etant deja identifie comme plafonne (oracle ≈0.907 sous la cible 0.9278), quelle
   priorite relative donneriez-vous entre (a) retenter GRPO avec une configuration plus
   agressive, (b) integrer un second modele VLM d'architecture differente (candidat envisage :
   TrOCR-large-handwritten, beaucoup plus leger, pre-entraine sur de l'ecriture manuscrite
   IAM, architecture encoder-decoder dediee OCR plutot qu'un LLM generaliste) pour diversifier
   le vote, ou (c) une autre direction non envisagee ici ?
