"""Normalisation par x-height : met le corps du texte à une taille constante.

Problème mesuré sur 500 images d'entraînement : en normalisant sur la hauteur de l'IMAGE
(ce que fait le pipeline actuel), la part occupée par le texte varie de 0.27 à 0.93 selon
les images. Après resize à 96px, la hauteur effective du corps de texte va donc de 40px
(p10) à 77px (p90) -- une variabilité de 1.94x, écart-type relatif 24.4%.

Cette variabilité ne porte aucune information : elle reflète seulement la marge blanche
laissée au découpage des lignes. Le réseau doit pourtant dépenser de la capacité à l'absorber.
C'est aussi ce qui explique l'échec de h=128 : agrandir uniformément ne rend pas les images
comparables entre elles.

La normalisation canonique en OCR se fait sur la x-height (hauteur des minuscules), pas sur
la boîte englobante. On estime donc la bande d'encre, puis on redimensionne pour que cette
bande fasse une taille FIXE, en conservant une marge proportionnelle pour les ascendantes
et descendantes (sinon on couperait les hampes des b/d/l et les jambages des p/g/y).

Avec X_HEIGHT_TARGET=32 et MARGIN_RATIO=1.0, la hauteur totale reste 96px : l'architecture
du réseau est inchangée, seul le contenu devient cohérent d'une image à l'autre.
"""
import cv2
import numpy as np

# Réglages corrigés après inspection visuelle. La version initiale utilisait LOW/HIGH=0.10/0.90
# avec MARGIN_RATIO=1.0 : mais cette bande capture l'étendue TOTALE du texte (ascendantes et
# descendantes comprises), qui fait déjà ~64% de la hauteur d'image en médiane. Ajouter une
# marge d'une bande de chaque côté donnait un recadrage de 1.92x la hauteur d'origine, donc
# beaucoup de blanc ajouté puis tout ramené à 96px : le texte finissait DEUX FOIS plus petit
# qu'avant et la résolution horizontale était perdue. Les chiffres de variabilité étaient bons,
# mais l'image était dégradée -- seule l'inspection visuelle l'a montré.
# On délimite donc l'encre quasi entièrement (2%-98%) et on n'ajoute qu'une petite marge
# proportionnelle, ce qui normalise l'échelle sans rétrécir le contenu.
X_HEIGHT_TARGET = 96        # hauteur cible du texte + marges (= hauteur d'entrée du réseau)
MARGIN_RATIO = 0.08         # marge (fraction de la bande) au-dessus et en dessous
LOW, HIGH = 0.02, 0.98      # quantiles d'encre cumulée délimitant l'étendue du texte
MIN_BAND_FRAC = 0.05        # garde-fou : bande jugée non fiable en dessous
MAX_BAND_FRAC = 0.98


def estimate_text_band(img):
    """Renvoie (haut, bas) de la bande contenant le corps du texte, ou None si peu fiable."""
    _, binary = cv2.threshold(img, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    profile = binary.sum(axis=1).astype(np.float64)
    total = profile.sum()
    if total <= 0:
        return None
    cumulative = np.cumsum(profile) / total
    top = int(np.searchsorted(cumulative, LOW))
    bottom = int(np.searchsorted(cumulative, HIGH))
    band = bottom - top
    if band < 1:
        return None
    frac = band / img.shape[0]
    if frac < MIN_BAND_FRAC or frac > MAX_BAND_FRAC:
        return None          # profil douteux (image quasi vide, ou bruit sur toute la hauteur)
    return top, bottom


def normalize_xheight(img, x_height_target=X_HEIGHT_TARGET, margin_ratio=MARGIN_RATIO,
                       max_width=None):
    """Recadre sur la bande de texte et redimensionne pour une x-height constante.

    Repli sur la normalisation par hauteur d'image si la bande n'est pas détectable, afin de
    ne jamais produire d'image dégénérée sur les cas difficiles (pages très abîmées, quasi vides).
    """
    out_height = int(round(x_height_target))
    band = estimate_text_band(img)

    if band is None:
        resized = cv2.resize(img, (max(1, round(img.shape[1] * out_height / img.shape[0])),
                                    out_height), interpolation=cv2.INTER_AREA)
        return _clip_width(resized, max_width), False

    top, bottom = band
    x_height = bottom - top
    margin = margin_ratio * x_height
    y0 = int(round(top - margin))
    y1 = int(round(bottom + margin))

    # Le recadrage peut sortir de l'image : on complète en blanc plutôt que de rogner, sinon
    # l'échelle finale serait faussée par un cadre tronqué.
    pad_top = max(0, -y0)
    pad_bottom = max(0, y1 - img.shape[0])
    y0, y1 = max(0, y0), min(img.shape[0], y1)
    crop = img[y0:y1, :]
    if pad_top or pad_bottom:
        crop = cv2.copyMakeBorder(crop, pad_top, pad_bottom, 0, 0,
                                   cv2.BORDER_CONSTANT, value=255)
    if crop.shape[0] < 2:
        crop = img

    scale = out_height / crop.shape[0]
    new_w = max(1, int(round(crop.shape[1] * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(crop, (new_w, out_height), interpolation=interp)
    return _clip_width(resized, max_width), True


def _clip_width(img, max_width):
    if max_width is not None and img.shape[1] > max_width:
        return img[:, :max_width]
    return img
