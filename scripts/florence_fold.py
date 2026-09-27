"""Line folding for square-input OCR models (Florence-2 wants 768x768): a 17:1 text line is cut into K pieces at low-ink columns and the pieces are stacked
top to bottom (reading order preserved) on a white square canvas, instead of squashing the whole line."""
import numpy as np
from PIL import Image


def fold_line(im, size=768, max_k=6, seg_aspect=6.0, margin=6, gap=10, jitter=0.0, rng=None):
    im = im.convert("RGB"); w, h = im.size
    def scale_for(k):          # text scale if the line is cut in k equal pieces and stacked in the square
        return min((size - 2 * margin) / (w / k), (size - (k + 1) * gap) / (k * h))
    K = max(range(1, max_k + 1), key=lambda k: (scale_for(k), -k))       # the k that makes the text largest (ties -> fewer pieces)
    cuts = [0, w]
    if K > 1:
        g = np.asarray(im.convert("L"), dtype=np.float32); bg = np.percentile(g, 90); ink = (g < bg - 35).sum(0).astype(np.float32)
        k = 15; ink = np.convolve(ink, np.ones(k) / k, mode="same"); cuts = [0]
        for j in range(1, K):
            target = int(j * w / K); win = int(0.08 * w); lo, hi = max(cuts[-1] + 10, target - win), min(w - 10 * (K - j), target + win)
            if hi <= lo: lo, hi = target, target + 1
            c = lo + int(np.argmin(ink[lo:hi]))
            if jitter and rng is not None: c = int(np.clip(c + rng.integers(-int(jitter * w), int(jitter * w) + 1), lo, hi - 1))
            cuts.append(c)
        cuts.append(w)
    segs = [im.crop((cuts[j], 0, cuts[j + 1], h)) for j in range(K)]
    sw = max(s.size[0] for s in segs); sh = sum(s.size[1] for s in segs)
    s = min((size - 2 * margin) / sw, (size - (K + 1) * gap) / sh)
    canvas = Image.new("RGB", (size, size), (255, 255, 255)); y = gap
    for seg in segs:
        r = seg.resize((max(1, int(seg.size[0] * s)), max(1, int(seg.size[1] * s))), Image.BICUBIC); canvas.paste(r, (margin, y)); y += r.size[1] + gap
    return canvas, K
