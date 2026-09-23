# Références

Chaque entrée a été **vérifiée le 2026-09-19** sur la page de l'éditeur, d'arXiv, de Zenodo ou de Hugging Face
(le lien est donné). Ce qui n'a pas pu être vérifié est dit explicitement à la fin de l'entrée ou dans la section
« Ce qui reste non vérifié ». Les références sont numérotées `[R1]`... ; `STRATEGY.md` et le code y renvoient.

## A. Articles dont les résultats ou la méthode sont utilisés

**[R1] Archibald, T. et Martinez, T. (2025).** *Improving MLLM Historical Record Extraction with Test-Time Image
Augmentations.* arXiv:2509.09722 (v1, 10 septembre 2025), Brigham Young University.
https://arxiv.org/abs/2509.09722 — Texte intégral : https://arxiv.org/html/2509.09722v1
- Vérifié : six familles d'augmentation (flou+redimensionnement, balayage de taille, bruit gaussien, **décalage de
  pixels avec marge (« Pad »)**, déformation de grille, température) ; CER **9,0 %** pour la référence à un seul
  échantillon (Tableau 1) et **7,4 %** en consensus de 10 échantillons avec « Pad » ; modèle Gemini 2.0 Flash ; aligneur
  de type Needleman–Wunsch.
- **Nuance importante** : les données sont **622 images d'actes de décès de Pennsylvanie (début du 20e siècle), et
  la mesure porte sur 3 684 champs « nom »**, pas sur des lignes de texte complètes.
- Utilisé pour : `src/tta.py` (vote positionnel après alignement). Notre mesure locale contredit le papier sur un
  point : « Pad » est destructeur dans notre pipeline (voir `STRATEGY.md`, section TTA).

**[R2] Shonenkov, A., Karachev, D., Novopoltsev, M., Potanin, M. et Dimitrov, D. (2021).** *StackMix and Blot
Augmentations for Handwritten Text Recognition.* arXiv:2108.11667 (26 août 2021).
https://arxiv.org/abs/2108.11667
- Vérifié : titre, auteurs, jeux de données d'évaluation (Bentham, IAM, Saint Gall), StackMix décrit comme une méthode de
  génération de « nouveau texte ».
- Utilisé pour : `scripts/stackmix_generate*.py`, `scripts/build_stackmix_bank*.py`. **Notre implémentation est une
  adaptation** (découpe de caractères par alignement forcé CTC sur les logits d'un CRNN, puis recollage) ; son écart
  exact avec la procédure du papier n'a pas été vérifié.

**[R3] Wortsman, M., Ilharco, G., Gadre, S. Y., Roelofs, R., Gontijo-Lopes, R., Morcos, A. S., Namkoong, H., Farhadi, A.,
Carmon, Y., Kornblith, S. et Schmidt, L. (2022).** *Model soups: averaging weights of multiple fine-tuned models
improves accuracy without increasing inference time.* ICML 2022. arXiv:2203.05482. https://arxiv.org/abs/2203.05482
- Utilisé pour : `scripts/merge_lora_soup.py`. Nous faisons une moyenne **uniforme** 50/50 des deltas LoRA (identité
  algébrique exacte par concaténation de blocs), pas la « greedy soup » du papier. Résultat : gain nul en arbitrage.

**[R4] Li, Y., Chen, D., Tang, T. et Shen, X. (2025).** *HTR-VT: Handwritten text recognition with vision transformer.*
Pattern Recognition, vol. 158, article 110967. arXiv:2409.08573. https://arxiv.org/abs/2409.08573
- Vérifié : auteurs, revue, méthode (CNN + encodeur ViT, optimiseur SAM, masque de « spans »).
- Utilisé pour : tentative de portage, **abandonnée** après 4 échecs (`STRATEGY.md`). Le journal citait à tort
  « Zhao et al. » : corrigé.

**[R5] Foret, P., Kleiner, A., Mobahi, H. et Neyshabur, B. (2021).** *Sharpness-Aware Minimization for Efficiently
Improving Generalization.* arXiv:2010.01412. https://arxiv.org/abs/2010.01412
- Utilisé pour : SAM dans la tentative HTR-VT [R4]. Lieu de publication (ICLR 2021) non vérifié.

**[R6] Bai, S. et al. (2025).** *Qwen2.5-VL Technical Report.* arXiv:2502.13923 (19 février 2025, 27 auteurs).
https://arxiv.org/abs/2502.13923
- Utilisé pour : modèles de base `Qwen/Qwen2.5-VL-3B-Instruct` et `-7B-Instruct`. Le 7B est sous licence **Apache-2.0**,
  téléchargement libre (vérifié : https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct). Pour le **3B, la licence n'est
  pas affichée dans l'extrait obtenu : non vérifiée** ; le modèle est téléchargeable librement.

**[R7] Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L. et Chen, W. (2021).** *LoRA: Low-Rank
Adaptation of Large Language Models.* arXiv:2106.09685. https://arxiv.org/abs/2106.09685 — adaptation utilisée pour
tous les entraînements Qwen (rang 16, alpha 32).

**[R8] Dettmers, T., Pagnoni, A., Holtzman, A. et Zettlemoyer, L. (2023).** *QLoRA: Efficient Finetuning of Quantized
LLMs.* arXiv:2305.14314. https://arxiv.org/abs/2305.14314 — quantification 4 bits NF4 + double quantification, recette
du Qwen 7B.

**[R9] Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., Zhang, H., Zhang, M., Li, Y. K., Wu, Y. et Guo, D. (2024).**
*DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.* arXiv:2402.03300.
https://arxiv.org/abs/2402.03300 — introduit GRPO (vérifié dans le résumé). Utilisé pour `src/grpo.py`
(2 rounds testés, résultat négatif).

**[R10] Li, M., Lv, T., Chen, J., Cui, L., Lu, Y., Florencio, D., Zhang, C., Li, Z. et Wei, F. (2023).** *TrOCR:
Transformer-based Optical Character Recognition with Pre-trained Models.* AAAI 2023 (arXiv:2109.10282, 21 septembre
2021). https://ojs.aaai.org/index.php/AAAI/article/view/26538 — base de TRIDIS ; TrOCR-large-handwritten fine-tuné (abandonné).

**[R11] Shi, B., Bai, X. et Yao, C. (2017).** *An End-to-End Trainable Neural Network for Image-Based Sequence
Recognition and Its Application to Scene Text Recognition.* IEEE TPAMI 39(11):2298-2304. DOI 10.1109/TPAMI.2016.2646371
(arXiv:1507.05717). — Architecture CRNN. Nos CRNN (CNN + BiLSTM + CTC sur lignes de texte) en sont une adaptation.

**[R12] Graves, A., Fernández, S., Gomez, F. et Schmidhuber, J. (2006).** *Connectionist temporal classification:
labelling unsegmented sequence data with recurrent neural networks.* ICML 2006, p. 369-376.
DOI 10.1145/1143844.1143891 — fonction de perte et alignement forcé (`src/forced_align.py`).

**[R13] Fiscus, J. G. (1997).** *A post-processing system to yield reduced word error rates: Recognizer Output Voting
Error Reduction (ROVER).* IEEE ASRU Workshop, Santa Barbara, p. 347-352.
https://www.nist.gov/publications/post-processing-system-yield-reduced-word-error-rates-recognizer-output-voting-error
— inspiration du vote de plusieurs systèmes. Notre vote est un vote **positionnel après alignement** au niveau caractère
(`src/tta.py`), puis un arbitrage par ligne.

**[R14] Needleman, S. B. et Wunsch, C. D. (1970).** *A general method applicable to the search for similarities in the
amino acid sequence of two proteins.* J. Mol. Biol. 48(3):443-453. PMID 5420325 — alignement global (`src/tta.py`).

**[R15] Zuiderveld, K. (1994).** *Contrast Limited Adaptive Histogram Equalization.* Graphics Gems IV, p. 474-485.
DOI 10.5555/180895.180940 — prétraitement CLAHE (`src/preprocess.py`).

**[R16] Brants, T., Popat, A. C., Xu, P., Och, F. J. et Dean, J. (2007).** *Large Language Models in Machine
Translation.* EMNLP-CoNLL 2007, p. 858-867. https://aclanthology.org/D07-1090 — **« stupid backoff »**, lissage du
modèle de langue caractère de production (`src/lm.py`).

**[R17] Kneser, R. et Ney, H. (1995).** *Improved backing-off for m-gram language modeling.* ICASSP 1995, vol. 1,
p. 181-184. — testé (`src/lm_kn.py`), moins bon que [R16] sur nos données.

## B. Modèles pré-entraînés tiers

**[R18] TRIDIS v2.** Sergio Torres Aguilar. https://huggingface.co/magistermilitum/tridis_v2_HTR_historical_manuscripts
- Vérifié sur la fiche : licence **MIT** ; base `microsoft/trocr-large-handwritten` ; 2 950 pages / 245 000 lignes
  (latin médiéval, ancien français, ancien espagnol et allemand médiéval — « Middle German » sur la fiche —, 11e-16e siècles) plus 400 000 lignes
  synthétiques (GAN) ; CER 0,05-0,10 et WER 0,13-0,24 sur trois jeux externes.
- Articles associés cités **par la fiche** : Torres Aguilar et Jolivet (2023), *Handwritten Text Recognition for
  Documentary Medieval Manuscripts*, J. Data Mining and Digital Humanities (https://hal.science/hal-03892163) ; Torres
  Aguilar (2023, https://hal.science/hal-04716654). Ces deux liens HAL n'ont pas été ouverts.

**[R19] CATMuS.** Clérice, T., Pinche, A., Vlachou-Efstathiou, M., Chagué, A., Camps, J.-B. et al. (2024). *CATMuS
Medieval: A multilingual large-scale cross-century dataset in Latin script for handwritten text recognition and beyond.*
ICDAR 2024. https://link.springer.com/chapter/10.1007/978-3-031-70543-4_11
- Modèles Kraken (Zenodo) : **CATMuS Medieval** DOI 10.5281/zenodo.12743230 (vieux/moyen français, latin, espagnol,
  italien ; transcriptions graphématiques) et **CATMuS-Print [Large]** DOI 10.5281/zenodo.10592716 (imprimés, plusieurs
  langues et siècles). Le journal a écarté le second (domaine imprimé) : cohérent avec sa description.
- Auteurs des enregistrements Zenodo eux-mêmes : non relevés (la page a expiré, erreur 504).

**[R20] Kraken.** Moteur ATR utilisé pour les tentatives `ketos train` (abandonnées). Documentation : https://kraken.re.
Auteurs et version : non vérifiés dans cette passe.

## C. Contexte utilisé pour situer nos résultats

**[R21] Humphries, M., Leddy, L. C., Downton, Q., Legace, M., McConnell, J., Murray, I. et Spence, E. (2024).**
*Unlocking the Archives: Large Language Models Achieve State-of-the-Art Performance on the Transcription of Handwritten
Historical Documents.* arXiv:2411.03340. https://arxiv.org/abs/2411.03340
- Vérifié sur le texte : documents anglais, CER strict de **7,3 % à 11,0 %** pour les LLM (meilleur : un LLM commercial,
  7,3 %) et **8,0 %** pour Transkribus (Titan Super Model). Jeu de données différent du nôtre : **non comparable
  directement**. Seules les mesures « strictes » ont été relevées.

**[R22] Ehrmann, M., Boros, E., Opitz, J., Michail, A., Wagner, F. et Clematide, S. (2026).** *ICDAR 2026 HIPE-OCRepair
Competition on LLM-Assisted OCR Post-Correction for Historical Documents.* arXiv:2607.08143 (9 juillet 2026).
https://arxiv.org/abs/2607.08143
- Vérifié : « low-noise historical text remains inherently sensitive to over-correction: when the input is already
  relatively accurate, even small unnecessary edits can degrade the transcription ». Cité dans `STRATEGY.md` pour
  expliquer l'échec de la correction de casse.

## D. Compétition

**[R23] Page Zindi.** https://zindi.world/competitions/road-barbados-historic-handwriting-challenge (`zindi.africa`
redirige ici). Organisateur : Zindi, avec GovTech Barbados et le Reclaiming Our Atlantic Destiny Programme. Fin :
**4 octobre 2026**. Métrique : WER et CER pondérés, 0,5 chacun. Selon l'extrait de la page :
modèles pré-entraînés permis « as long as they are openly available to everyone » ; seuls les jeux de données fournis
peuvent être utilisés ; solutions open source uniquement, pas d'AutoML ; le jeu de données fourni **ne peut pas être
partagé publiquement, déposé dans des dépôts, ni utilisé hors de la compétition**. *Extrait obtenu par résumé
automatique de la page : relire la clause exacte avant toute décision.*

## Ce qui reste non vérifié

- Licence de `Qwen/Qwen2.5-VL-3B-Instruct` (la page n'affiche pas la licence dans l'extrait obtenu).
- Lieu de publication de [R5] (SAM), [R7] (LoRA) et [R8] (QLoRA) : seuls les identifiants arXiv sont vérifiés.
- Auteurs et version de Kraken [R20] ; auteurs des enregistrements Zenodo [R19] ; liens HAL de [R18].
- L'écart précis entre notre StackMix et la procédure de [R2].

## Affirmations du projet **non sourcées** ou corrigées

1. **« Notre CER (5,3 %) bat le SOTA publié sur l'anglais historique (7,07 %) »** (`STRATEGY.md`) : le chiffre 7,07 %
   est **introuvable** (il n'apparaît pas dans [R21], seule source plausible trouvée). Ne pas le citer. Le plus proche
   publié est [R21] (7,3 % pour le meilleur LLM, 8,0 % pour Transkribus, sur un autre corpus). Annoté dans le journal.
2. **« Zhao et al. 2025 »** pour HTR-VT : erreur, le premier auteur est **Li** [R4]. Corrigé.
3. **`src/tta.py`** disait que [R1] rapporte « CER 9,0 % → 7,4 % sur des documents historiques » : exact, mais sur des
   champs « nom » d'actes de décès. Docstring corrigée.
4. StackMix [R2], model soups [R3], CRNN [R11] et CTC [R12] étaient utilisés sans citation : ajoutés.
