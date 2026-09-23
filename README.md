# R.O.A.D. Barbados Historic Handwriting Challenge (Zindi)

Reconnaissance de lignes manuscrites (anglais du 17e siecle, ecriture secretaire). Score public (**formule
verifiee le 2026-09-19 a 9 decimales sur notre ligne du classement**) :
`0.5*(1 - mots_modifies_par_ligne/12) + 0.5*(1 - caracteres_modifies_par_ligne/55)` ; les colonnes « WER/CER Weighted »
du classement sont des MOYENNES D'EDITIONS PAR LIGNE, pas des taux. Une edition de mot vaut 55/12 = 4.58 editions de
caractere. Cloture : 2026-10-04.

| Document | Role |
|---|---|
| `README.md` (ce fichier) | Vue d'ensemble et **procedure de reproduction** |
| `SUBMISSIONS.md` | Registre : chaque fichier de `submissions/` -> script -> score public |
| `STRATEGY.md` | Journal chronologique de toutes les decisions, mesures, echecs et corrections |
| `REFERENCES.md` | Bibliographie **verifiee** (23 entrees), ce qui reste non verifie, affirmations non sourcees |

## Etat actuel

Meilleur score public : **0.911682805**, fichier `submissions/vote4_qwen_arbitrated_11way_v30.csv`.
Approche : 3 CRNN (CNN+BiLSTM+CTC, decodage par beam search + modele de langue caractere) et 11 candidats
issus de modeles de langage vision (Qwen2.5-VL 3B et 7B en LoRA, TRIDIS/TrOCR ecartes du pool final). Pour
chaque ligne, un arbitrage garde le texte **entier** du candidat le plus proche du consensus des 3 CRNN, puis
un vote caractere par caractere (3 CRNN + candidat, poids 2.5).

## Regles de la competition et donnees

- Seules les donnees fournies servent a l'entrainement. Les modeles pre-entraines ouverts sont autorises
  (Qwen2.5-VL-Instruct 3B/7B, base de TRIDIS ; voir `STRATEGY.md`, sections « Competition rules » et TRIDIS
  pour la verification d'admissibilite). Les donnees synthetiques StackMix sont recombinees **a partir des
  seules images d'entrainement fournies**. Aucun corpus externe.
- Les donnees de la competition ne sont **pas** versionnees (`.gitignore`) : les telecharger depuis Zindi
  dans `data/raw/` (`Train.csv`, `Test.csv`, `SampleSubmission.csv`) et les images dans
  `data/kaggle_dataset/images/`.
- Validation : 475 identifiants figes (`data/frozen_val_ids.csv`, `scripts/frozen_val_ids.py`), 2 lignes mal
  etiquetees exclues (`79tMUVyfIdy3GzkG`, `F8DYDDp2AvW9Dytw`). Ne jamais regenerer ce split.
- Pseudo-labels : 166 lignes extraites de **predictions sur le test** (`scripts/extract_pseudo_labels.py`).
  Pratique transductive utilisee dans la lignee du record ; **a confirmer par rapport au reglement avant la
  soumission finale** (point ouvert, non tranche dans le journal).
- **Points de conformite a confirmer avant la soumission finale** (details et sources : `REFERENCES.md` [R23], [R6]) :
  1. Le reglement Zindi, d'apres l'extrait de la page, interdit de partager le jeu de donnees publiquement ou de le
     deposer dans des depots. Les donnees sont dans des datasets Kaggle **prives**, partages avec le compte `daniokodan`
     (decrit dans le journal comme un collaborateur **externe**). A verifier : clause exacte, et statut de cette personne
     (membre declare de l'equipe Zindi ?).
  2. Licence de `Qwen/Qwen2.5-VL-3B-Instruct` non verifiee (le 7B est Apache-2.0). Le modele est librement telechargeable,
     ce que la regle (« openly available to everyone ») exige.

## Structure

```
src/        briques reutilisables : split, LM caractere, beam search LM, vote positionnel (tta.py),
            alignement force CTC, metriques officielles (metrics.py)
scripts/    build_*_notebook.py  -> generent les notebooks d'entrainement/inference (Kaggle)
            decode_test_*.py     -> decodage test + vote/arbitrage, produisent submissions/*.csv
            validate_*.py        -> validations sur le val (hold-out + bootstrap)
notebooks/  un dossier par notebook genere ; kaggle_output_* = sorties telechargees (non versionnees)
data/       donnees et artefacts intermediaires (non versionnes)
submissions/ fichiers soumis (voir SUBMISSIONS.md)
```

## Environnement

- **Local (CPU)** : Python 3.13, dependances dans `requirements.txt`. Suffit pour decoder, voter, arbitrer
  et valider.
- **GPU (Kaggle, T4)** : les notebooks installent eux-memes leurs dependances. Qwen 3B : `torch==2.4.1`
  (cu118), `transformers>=4.49`, `peft`, `accelerate`, `qwen-vl-utils[decord]`. Qwen 7B : torch livre par
  Kaggle, quantification 4-bit NF4 (bitsandbytes). Modeles telecharges depuis le Hub Hugging Face.
- Quota Kaggle : 30 h GPU par semaine et par compte, 2 sessions GPU simultanees par compte, 12 h max par
  session. **Aucune methode d'API pour annuler un kernel** (interface web uniquement).
- Jetons : jamais dans les fichiers. Variables d'environnement `KAGGLE_API_TOKEN`, `IBRAHIM_KAGGLE_TOKEN`,
  `ARTHUR_KAGGLE_TOKEN`.

## Reproduire le meilleur fichier

**Etape 1 : les artefacts d'entree** (necessitent GPU, plusieurs heures). Les decodages locaux lisent :

- les logits test des 3 CRNN : `notebooks/kaggle_output_{stackmix,h128,v13}/{test_logits.npz,vocab.json}` ;
- 11 fichiers de predictions test, un par candidat :

| Candidat | Fichier attendu | Produit par |
|---|---|---|
| record (7 ep., integral) | `notebooks/kaggle_output_qwen_fulldata_ibrahim/qwen_fulldata_test_preds.csv` | `build_qwen_fulldata_notebook.py`, depuis le checkpoint « round 7 » (5 ep.) |
| stackmix_v1 | `notebooks/kaggle_output_qwen_stackmix_native/submission.csv` | `build_stackmix_bank_native.py` + `stackmix_generate_native.py` + `build_qwen_stackmix_native_notebook.py` avec `N_STACKMIX = 800`, `MAX_WALL_HOURS = 5.0` (le script est aujourd'hui regle sur 2000) |
| stackmix_v2 | `notebooks/kaggle_output_qwen_stackmix_native_v2/submission.csv` | meme builder, `N_STACKMIX = 2000` |
| soup | `notebooks/kaggle_output_qwen_soup_infer/submission.csv` | `merge_lora_soup.py` (record + stackmix_v1) puis `build_qwen_soup_infer_notebook.py` |
| round2 | `notebooks/kaggle_output_qwen_fulldata_round2/qwen_fulldata_r2_test_preds.csv` | `build_qwen_fulldata_notebook.py` depuis le checkpoint a 7 ep. |
| smooth | `notebooks/kaggle_output_qwen_fulldata_smooth/submission.csv` | `build_qwen_fulldata_smooth_notebook.py` |
| production (4 ep.) | `notebooks/kaggle_output_qwen_infer/submission.csv` | `build_qwen_lora_notebook.py` (rounds chaines) puis notebook d'inference `qwen_inference` |
| qwen7b (2 ep.) | `notebooks/kaggle_output_qwen7b_finetune/qwen7b_test_preds.csv` | `build_qwen7b_finetune_notebook.py` puis `build_qwen7b_test_infer_notebook.py` |
| pseudolabel (5 ep.) | `notebooks/kaggle_output_qwen_pseudolabel/submission.csv` | `extract_pseudo_labels.py` + `build_qwen_pseudolabel_notebook.py` |
| qwen_old | `notebooks/kaggle_output_qwen/submission.csv` | etat anterieur de `build_qwen_lora_notebook.py` (**etat exact non archive**) |
| grpo | `submissions/qwen_grpo_round2_v12.csv` | `build_qwen_grpo_notebook.py` puis `build_qwen_grpo_test_notebook.py` |

**Etape 2 : arbitrage et vote (CPU, ~8 min)** :

```bash
python scripts/decode_test_vote_qwen_arbitrated_nway.py \
    --extra qwen7b,pseudolabel,qwen_old,grpo \
    --out submissions/vote4_qwen_arbitrated_11way_v30.csv
```

Les fichiers ci-dessus sont des sorties locales de kernels Kaggle. Les donnees et checkpoints de depart
sont dans des datasets Kaggle **prives** (compte `modestesavadogomaths`) :
`barbados-htr-data`, `barbados-htr-stackmix`, `barbados-stackmix-native`, `barbados-pseudo-labels-round1`,
`barbados-qwen-round7-checkpoint`, `barbados-qwen-fulldata-7ep-checkpoint`, `barbados-v13-crnn-checkpoint`,
`barbados-h128-crnn-checkpoint`, `barbados-qwen7b-round1-checkpoint`, `barbados-qwen-soup-record-stackmix1`.

## Verification de reproductibilite

Le 2026-09-19, `submissions/vote4_qwen_arbitrated_3way_v27.csv` et `vote4_qwen_arbitrated_11way_v30.csv`
ont ete regeneres avec la commande ci-dessus (options `--pool` / `--extra`) et compares octet par octet a
l'original.

**Resultat (2026-09-19)** : `vote4_qwen_arbitrated_11way_v30.csv` est **reproduit octet pour octet** (meme sha256
`78e972f0607d3e3f...`, 0 ligne differente sur 1374) avec
`--extra qwen7b,pseudolabel,qwen_old,grpo`. Le decodage et l'arbitrage sont deterministes. `vote4_qwen_arbitrated_3way_v27.csv` est **lui aussi reproduit octet pour octet** (sha256 `2ae0936c7248655d...`, 0 ligne
differente) avec `--pool record,stackmix_v1,soup`, ce qui valide l'option `--pool`.

## Limites connues (a lire avant toute revue de code)

1. **Pas d'historique git du projet.** Le depot git est a la racine du dossier utilisateur et ne suit rien de
   ce projet. Des scripts ont ete modifies sur place au fil des runs (par exemple `N_STACKMIX` dans
   `build_qwen_stackmix_native_notebook.py`, les constantes de `decode_test_vote4_qwen_fulldata.py`).
   `SUBMISSIONS.md` donne, pour chaque fichier, les valeurs a remettre.
2. **Recettes CRNN incompletement archivees.** Les 3 checkpoints existent avec logits et
   `training_history.csv`. `stackmix` (12.9 M param., h=96, 3586 lignes reelles + 3000 StackMix 96 px,
   val de 512) : `build_notebook_h96_stackmix_best.py` est une **reconstruction**, pas le notebook
   d'origine. `h128` (15.0 M param., memes donnees) : `build_notebook.py`. `v13` (55 epochs, logits val
   sur les 475 lignes figees) : **recette non retrouvable** (son journal Kaggle est vide) ; seuls le checkpoint,
   les logits et `training_history.csv` sont conserves.
3. **Non-determinisme.** Le journal signalait l'absence de `cudnn.deterministic` et l'usage de
   `DataLoader(num_workers>0)` avec augmentation aleatoire ; non verifie depuis. Un re-entrainement ne
   redonnera pas les memes poids. Les graines utilisees : 42 par defaut, 7 et 11 pour les lignages `x1`/`y1`.
4. **Revisions des modeles non figees.** `Qwen/Qwen2.5-VL-3B-Instruct` et `-7B-Instruct` sont charges sans
   `revision=` : une mise a jour du Hub peut changer le point de depart.
5. **Le decodage seul est deterministe** (beam search et vote) : a poids et logits identiques, la sortie est
   identique. C'est ce que verifie la section ci-dessus.
