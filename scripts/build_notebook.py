"""Generates notebooks/train_crnn.ipynb from cell source strings (avoids hand-writing ipynb JSON)."""
import json
from pathlib import Path

from frozen_val_ids import FROZEN_VAL_IDS

CELLS = []


def code(src: str):
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                   "outputs": [], "source": src.strip("\n").splitlines(keepends=True)})


def md(src: str):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)})


md("""
# Barbados Historic Handwriting Challenge — CRNN + CTC baseline

Line-level HTR on 17th-18th century secretary-hand legal documents.
Metric: `0.7 * CER + 0.3 * WER` (per Zindi Kraken-OCR starter `eval_metrics.py`).

Attach the dataset `barbados-htr-data` (Add Data) before running.
""")

md("""
## GPU compat fix

Kaggle's default GPU assignment for this account is a Tesla P100 (Pascal, sm_60), but the
preinstalled PyTorch build in this image only ships kernels for sm_70+ (it silently dropped
Pascal support). Reinstalling a cu118 build restores sm_60 kernels regardless of which GPU
Kaggle assigns.
""")

code("""
import subprocess, sys
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q",
     "torch==2.4.1", "--index-url", "https://download.pytorch.org/whl/cu118"],
    check=True,
)
""")

code("""
import os, re, json, math, random, time
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Sampler

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

import glob
print("=== /kaggle/input contents ===")
for root, dirs, files in os.walk("/kaggle/input"):
    depth = root.count(os.sep)
    if depth > 3:
        continue
    print(root, "dirs:", dirs, "files:", files[:5], f"(+{len(files)-5} more)" if len(files) > 5 else "")

DATA_DIR = None
for root, dirs, files in os.walk("/kaggle/input"):
    if "Train.csv" in files:
        DATA_DIR = root
        break
if DATA_DIR is None:
    raise FileNotFoundError("Could not locate Train.csv under /kaggle/input — see listing above")
print("Resolved DATA_DIR:", DATA_DIR)

IMAGE_DIR = f"{DATA_DIR}/images"
OUT_DIR = "/kaggle/working"

STACKMIX_DIR = None
for root, dirs, files in os.walk("/kaggle/input"):
    if "stackmix_train.csv" in files:
        STACKMIX_DIR = root
        break
print("Resolved STACKMIX_DIR:", STACKMIX_DIR)

TARGET_HEIGHT = 96   # h=128 was tried (deep error analysis found the "large-scan" cluster has
                     # 2.35x the CER of "small-scan") but came back WORSE after LM decode under
                     # the corrected metric (0.1265 vs h=96's 0.1188, verified via the same
                     # eval methodology on both) -- reverted. Higher resolution didn't help here.
MAX_WIDTH = 3072     # verified: only 0.10% of lines truncate at this cap when resized to h=96
                     # (measured directly against Train.csv, not assumed).
BATCH_SIZE = 16
EPOCHS = 55
LR = 5e-4
WEIGHT_DECAY = 1e-4
VAL_FRAC = 0.12
PATIENCE = 10  # early stopping on val CER
USE_XHEIGHT = True   # recadre sur l'encre avant le resize (voir normalize_xheight)
USE_STACKMIX = True  # mix in synthetic StackMix lines (train split only, val stays 100% real)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", DEVICE)
""")

md("## Vocabulary (built from full Train.csv so the output space covers all target characters)")

code("""
BLANK = "<blank>"

def build_vocab(texts):
    chars = set()
    for t in texts:
        chars.update(t)
    return [BLANK] + sorted(chars)

class CharTokenizer:
    def __init__(self, vocab):
        self.vocab = vocab
        self.char_to_idx = {c: i for i, c in enumerate(vocab)}
        self.blank_idx = 0

    def encode(self, text):
        return [self.char_to_idx[c] for c in text]

    def decode_greedy(self, indices):
        out, prev = [], None
        for idx in indices:
            if idx != prev and idx != self.blank_idx:
                out.append(self.vocab[idx])
            prev = idx
        return "".join(out)

    @property
    def num_classes(self):
        return len(self.vocab)

train_full_df = pd.read_csv(f"{DATA_DIR}/Train.csv")
vocab = build_vocab(train_full_df.Target.tolist())
tok = CharTokenizer(vocab)
print("num_classes:", tok.num_classes)
json.dump(vocab, open(f"{OUT_DIR}/vocab.json", "w"), ensure_ascii=False, indent=2)
""")

md("## Group-aware train/val split (near-duplicate lines share a normalized-prefix group so they don't leak across the split)")

code(f"""
# Confirmed bad labels (image/text mismatch): 79tMUVyfIdy3GzkG from the original data audit,
# F8DYDDp2AvW9Dytw found via a systematic worst-CER scan against dumped train logits (image
# clearly reads different text than its label). Excluded before splitting.
BAD_IDS = {{"79tMUVyfIdy3GzkG", "F8DYDDp2AvW9Dytw"}}
train_full_df = train_full_df[~train_full_df.ID.isin(BAD_IDS)].reset_index(drop=True)

# FROZEN val split (475 IDs, generated once by src/split.py against the bad-ID-excluded data).
# NOT recomputed from GroupShuffleSplit here -- a fresh split silently shifts whenever anything
# upstream changes (adding a BAD_ID, editing the group-key function, etc.), which makes before/
# after model comparisons invalid even though they look apples-to-apples. Caught this the hard
# way: a model that looked better on a post-shift val set scored WORSE on the real Zindi test
# set than the model it was meant to replace. Re-splitting is now a deliberate, separate action.
FROZEN_VAL_IDS = ['0ItHi2DTkmP4b0MM', '0Uk8nMMGjepCrvvA', '0lz6epqbSN3Eof3i', '0mMw0RdPTZdCGBCC', '0wm1HqLu4ThzUoZj', '0z7Z59DyN3LPlqkC', '18UjwtvDYnHEwEgC', '1BlKycOk8YTM2B8P', '1VQZ8dS6YQpqJytO', '1VhSU5dvy8Tov9PH', '1pjoYKQeTKUoQlvi', '1r1HsYsEMpBUYQwA', '2AopDNk5l6orgapQ', '2BpLwzgiVzW1y7XC', '2K5sgBY468TW4yCq', '2KulvEqEEErpCOkf', '2S5gUysMmTj3H4KY', '2U9XCV3ZnyZHoIxQ', '2WuwF8h57zBZol9G', '2a3w6Toe13fcwRJ8', '2kNnsSVfQEilmkMF', '2m8vSp7Wvl9eweFm', '2ozi1Own8zA4ADUC', '3NyZ0vCSVx2mWPFY', '3YWtT2uTcrAfF4px', '3ZxOeKcOr5wUYyk0', '3lSgDEOX5mvP8W7f', '3qg0jJo2Yo49pD5j', '3qzKr9H1X0sTU4gk', '3sJrMg5dku8WylwZ', '3sxH9rFtmZzlhTmb', '3wPbWUgzZFBES3gG', '3zMguIvuDs29L7by', '4OmnsTRPo7WTOc9W', '4T3KjmXjntlgbIM8', '4iYTgLRt720bit5D', '54aEm8ZLLlX1G1Nf', '5EYrJvKYvSm5i9uY', '5IgPYtsrksWJ32rj', '5J5pKHkRykirtrFj', '5SBSKp2ISc5ugqwp', '5TTXn3gECMavptc6', '5W5FSWMGkLobvuFE', '5hLE76qPbcvAqmv4', '5lZQwhSdHxFoHmJT', '5qQyslLM4GClqCUn', '5z0BGufzQgliEu7p', '66nula27BklZydRK', '6DHI4NkeqhIhcdDk', '6ErMq1Ryw1OnL1Gs', '6JCca0D91NsPkad7', '6Qx3gbs34PyoyGTg', '6TGbOgWMsqjwJQ2V', '6TYkTUhfhTCOxfHT', '6jAabGcizwJKTnQq', '6jXh2H3x9exT8QzL', '6l9h1ovTqYyNTSkj', '6o52HAS5xDVfLgGi', '7C2xfIU1mdryRMMc', '7RjZGxVckf448wuU', '7S9DADWQidhMXVRf', '7cL8lDtLpRK0cLHf', '7jhrUxHqSgr3QHZt', '7oPYu2dmzIChuOWz', '7swjLY3My7twTDtr', '846T0J2zEimR7ned', '84S5jIc1xLJjBict', '8NzDIKPDzcK9HEne', '8RFbyc9FW5fEqIff', '8Vj3aw5va4nWnadb', '8nyC2jUQfe1uyCWU', '8rK9vd3ssp23kCg0', '8tEAUvCYPSashjd4', '8uwnh2ScFmF5elja', '92J6T9Y27xbF66Sg', '97N4C4A2ICG22rYN', '97V447T3ePCnrtDL', '9CvovHkThbE7kJHR', '9GpGG5k6a6TeuhrL', '9JvRXcUlofW9i70R', '9OjtR469Y3UPx98a', '9QqpCXY8tJQW63PU', '9XuqchsLQ2RpJR82', '9YeE14A7D64MKo7u', '9hPjXosn6qrdT3DS', '9mkgAzx0X5zK4gcV', '9mx4CCCsfQtLcxEf', '9xS5ZIMO6fgXpQQw', '9yvlFSFx7ZHrZfUB', 'ALHUjp89XlcCkOt0', 'AMEjNzwvy0hMlDBF', 'AVgRduqh3DYfucbY', 'AYjbsqpNC6pxLRPD', 'B4oK8r9BHsxGnTgZ', 'B5KC2V5tJ1WS4yLF', 'BCKdGWE6U6bPhHEk', 'BEmuQt3NatCL0WI8', 'BEqypcdb6M01LGrR', 'BSIVwpVQ86048HRM', 'BTbk77u5yXroUqQE', 'BUwcz5Ky6OhRUXv6', 'BZsYTf8BnHivfgE2', 'CMmUgt3PtqPMrZYZ', 'CV4viruPYWcHYAP0', 'CaYVhNs8WwmRNS6g', 'D3UuOLWU6rXF7Mf1', 'DIgJOd9EDN96TZrN', 'DPsYv0RW59CVFE6s', 'DX6jCOyJkMCWug7r', 'DdeGnixORSYzyV3e', 'Dh6qcbVPqLpIX8Je', 'DhMVyAAB8eaiuVz6', 'Di5Y120oFRllvWLn', 'DnNQujp3jIx9xwJb', 'Dr31M63JkeHjCs0q', 'E1ZA3zeU4p6II2Bv', 'E8AKQyIb5POysx2T', 'EASNjYXyJK56LqCo', 'EC06U91KV2mZpop1', 'EGV4gzx5BaHH9d4R', 'EHBoK6f9thISpuLc', 'EQUdngFutoHbXl4C', 'EZAmggQBwBAD3UdR', 'Ecq99AlkzRH1gDZf', 'Edih44tQyeVyN1VW', 'EjBHn3N8xcXDVSbw', 'EmuCWqijn9nSjj8k', 'Eul9z9usVSOF9KYp', 'Ev7vcuBkqs10IfIV', 'ExXxCyDlMNehTvsL', 'F11cuBXGia2Kji23', 'F3keWFupvrdGoJPy', 'FAEf3t1KKRIBpjJL', 'FBafS13DwW9hTVI4', 'FDwWTjwT3PDjoe0y', 'FGqBCNFdUaJPUobP', 'FMEaIydt5PpDWE6w', 'FQJmZRFAvKe4v5n6', 'FU6KMOCDjjkjSBt3', 'Fbs5fvY9uFI8OgpO', 'FqnUnttigcAxe3cZ', 'G6SmCstI4K5kmWN4', 'GJsLVh4T2uVbGKiP', 'GP88oBquqOJCxWNC', 'GQcMz6lRsraAnbYA', 'GVLnO1lH62DXnj7Y', 'GbgzzrI0akpBiId3', 'GjqXnDwNzHVzIRBl', 'GmLW0M416cgx4aXQ', 'HAeGBRWQSOHV9mWa', 'HSFHB8bewdGTWOZo', 'HXQ2351MEhrRHUOb', 'HnZzJDtDEU2FqaDb', 'Hqb4MdJdRxgka9Ha', 'I61wKPcFqjMrftjQ', 'I8qUb66NZYXfekjv', 'ICzejSWKCAFyjh8O', 'IDAdn1Ay5XL8Sb24', 'IMJvEoKbI5o17RTv', 'IV1mn6z8vNWCtF4c', 'IVzplfIgiUjOFB5r', 'Ia2gBi4qUxWzxczd', 'IcNepOR6soVfBgWO', 'IgKMWZY92AI3Z87V', 'Ih7yfJs1ON43xKmT', 'IriYg7VRBnc5QKda', 'IydfuYEg2S4fYFhn', 'IzB9V7t2TzLnBvy4', 'J7FZ3a98BRG7UiEF', 'JDOK60RkT379FsR1', 'JRHlvie8k6QHTIyB', 'JTuyMHsDGMBgYSh2', 'JnzsFi3ktxuXG6Vg', 'JugSMoVMoiDSkWFl', 'JznYIhpa8mjVZAit', 'K3wkW2JO57HZNxMr', 'K8ffUF0eWIXiiQE8', 'KIWQqJH0sSbiXXe3', 'KSoKgSeEhF8q2Tab', 'KbQrml0koVcUlm0n', 'KuNTsXOuYLiTehTJ', 'LDUIMQ5Q2O1e0itH', 'LE9SfjUUH2WXrDHf', 'LLuAmVR5uoXhuogp', 'LeHp1iS2EbcdrzAB', 'Lg2HfQPu6HKKSIHz', 'Lo17KAICfGBYQFeE', 'LtK0F9624Q5liVd8', 'M1wF2LuWweK9P0jq', 'M2tYuBGVbtrDmgqP', 'MCag8sQOPuxFa23o', 'MFkLAHVklUJGQ5vV', 'ModMWfT9r71Od6gR', 'MtCzWngHTnPqlTKb', 'NLRY0aR98J4GWWH7', 'NU5Mv17Kc03bfc8P', 'Ni8dhjp9FzmeEDtL', 'Nm5HMMlasx2ESS15', 'O4NvcCsc91FgWCTm', 'O5EVdjDUuhaa49w5', 'OJtuqPDbTO1uaObw', 'OOTo1bjmAqWhSOBM', 'OPirApb1YBhVAi22', 'OTYAxvEZLi2Xicpa', 'OUq92PlJ8EF47pHm', 'ObzTNx6ou067rS8f', 'Opq31fbBxXD05iNU', 'OvbXV946cT5L2fSx', 'OwAlLzxDwXsj0RW4', 'P0tGZtBQIumAzqNG', 'P4chgRiCnIo2fQ8H', 'PC5P9rdb2TxNFxXH', 'PEDuA2X7UMMTNVaB', 'PI50DgflUg697zXB', 'PPlOCYPiazmOtuKf', 'PU01tMPGFSrMTmSl', 'Pu2f8rpvIUc1r1Ef', 'QYlFnDLwDjoHUOgB', 'QaYo1SNJahmoZODO', 'QirrDMYOugoobTuo', 'R37EK4pEtfz52TcG', 'RObestZArY9gN9Ek', 'RkqQpvdPL1FKgT7o', 'RwbG7xTjBf8dAGNA', 'S6yTsKDfNACRbAR4', 'SUfGVwdgBo1evMXN', 'SXsuy7Issi0yomn0', 'ScMutGShr2TKEO1n', 'Slh3EWcEut52Hwms', 'T166DhJU0j1gO2Ik', 'T1q6KGtToB7krfHy', 'T8SgyApXyBlWjHrx', 'TB94EpdVwJvIleNB', 'TBVUAtdu7OM4KEOR', 'TGpukDGd2OG546C6', 'Td1i9ewd7Pgn4q12', 'UC6BfBqworx6qEkk', 'UJWwVHbmobHAOq0g', 'UL8ikhp4e6Ec55fN', 'UUwipoTjKC1a1rKP', 'Uy3WIdDJw0Okxq8G', 'V4fBfllhZvcWpUK0', 'V4lGCqOjZxAuz956', 'V7pi6arZR8rfpXIs', 'VAD5q7U25gBBimRK', 'VO4KBHOOIt6wEIoZ', 'VO8WpcESrIkQWSUa', 'VOBXTUIBGh34hetY', 'VYwKACuCFMM2fgRm', 'VgJNIQg859aBeFnO', 'VmfbvwCFeQc7nRdQ', 'W2KNy3XndBz3Dbaw', 'WKQjvXvHXpdamZ1w', 'WYhUkxAQvj6pYEnq', 'WaRyvzKsjCPAOmJa', 'WbWUD9VaX1QumiRz', 'WpIvFoB9JbSegK5i', 'X8eYlgiffdhHD9Gc', 'XBolZ9SHDdJp62hD', 'XEhKI7wvRtzdO9Pf', 'XHtvcSDP11Jybspx', 'XN6E32VUdTiHnJuQ', 'XRSdH1cm8ft5LV5K', 'XUA0j3jLtKmJfCpu', 'XVYxdHAl2IA6Iuys', 'XjXPcxrzrDPZ6vt1', 'XuuDAV1TBpVZtu4t', 'XwlpP5otmI1pUXZY', 'Y1oYwoioBBfGwcEz', 'Y9GsTDYv2epVWqXc', 'Y9vUpnwyAGZkiXWH', 'YRdcTS1AprPDtOXR', 'YXihu6wNMB3Eiu7B', 'Yid6ZCdtNOBegRdJ', 'YsJV2oQ87wPJ8BOk', 'Yvzd34vuEnHTOW91', 'Z5tVCCfLH7WIGpCr', 'ZNIAY93G9oOih7ld', 'ZSPjdaElcis1xRR6', 'ZiZWgpelxejKZpXf', 'Zk12mycgaFhjzgwP', 'ZlB14AiurFXG5dRc', 'a8xYoGsr4Qqt15Y6', 'aNZKsgtFwmNINTe5', 'ageXSAHAPsUBklxl', 'amRikgUPCDvNNdiw', 'av0mRQeo94gZ11Qk', 'azPlROYpxdSr4bQ5', 'bE4V6crlP4ow56DX', 'bGXbA2Pne8UpLvNP', 'bNx65z9FK6XOCxB5', 'bOI6uZuHCjnvFGsW', 'bQr93mpSCZaPc3K1', 'bTAWmN4PRvOeTpAJ', 'bWa40fopd11ROkUh', 'bcqSpAqCxHtAA5Zr', 'blV7vY7AZQ3VZprk', 'bx2sjjhylyRuRZqL', 'c0r4BZeEu2vgGJCb', 'c1xObXYvpF7zBB9Y', 'c6UBKLZPmMMqvec8', 'cQKL6J1nK2FzODpH', 'ccPugT9HO1r1VqLI', 'cgHXQVtbKWtO5num', 'clfk04xtmQVrfZUl', 'cta9imAKmAZ04jBJ', 'd75t4snl0VFahJwe', 'dVBC8xZ3r8KoNmt9', 'daVpziQl8f73e7TX', 'dhyxDNcxxlPJTeJT', 'drcLwoThq5YfYLBh', 'ds2yzgNWAo3MYQNa', 'eEvPnphCdiQ2w5np', 'eJDgcNQzOHuBtivW', 'eVTSLru10zQstBqX', 'ektv7klLjqZxyCRb', 'exmvmM2zho1BUFrW', 'fNmdSy5qBOKhjyZF', 'fZm2cAMACleXiIgu', 'ffuyWOTIut9bkyV1', 'frwEdBu7SI5SBXGB', 'fsGQONvf08WpRtoZ', 'fswCOIGD9ZW6cSPC', 'gCijUesXvSuLpTEB', 'gEiPmQy7GxcqUVYQ', 'gLJpzK5eYuCnRDBX', 'gNSav5n4F15yMnkU', 'gOw35akAEvvP5gl6', 'gXd9E6aDhBprJx3Y', 'gXzGIuLlzzoEOUba', 'gZTYL1EmGfQU3ZRK', 'h14ckzi9DczzsJM5', 'h6K4p3CNd3kkPV5M', 'hTfSt1GltO42f1Vt', 'hkpHTX1PWi2MRAY8', 'hu97IL71fkZBI4zW', 'hv7ntDpxZxQk8HZN', 'iOGqwAEUNClpiZcd', 'iUu28y9QRMj4tUFA', 'icFv4Q6icqzY5L6d', 'ihXhjbXkNf4STnGf', 'isjAKVuE4uo1SIve', 'j3NPdohPclRG3CLu', 'j3m24ehi8mj7TCsX', 'j5pSJnzITPaBdYf3', 'jqDuvvjAD8i5dRpz', 'ju1xBfrrg7jQ9TWS', 'jz8ixQ85YgTEsmhR', 'k15qV1Sfsbydk2KX', 'k1bMglshIVzkeQWa', 'kA6SRqHGeavSbpLf', 'kpDU9eaVcRRA3HE3', 'kqDffZCJGERWXwaU', 'lX9s1LYu4gomLBB0', 'lbTdtygujA5uqy80', 'ly9oRp3bIX6dY8V6', 'mDcut1Oit1ufRONd', 'mQVgQmjTqVvi2SC8', 'mRWOIsDzWyMf4MZw', 'mTqwzHR4GSr68Hzv', 'mUYiTCH9nMAXVLlf', 'mYSNrdDP8aeyQrQ2', 'mgMCJ0LNM69dffZr', 'moorrnE6QA1EQZn9', 'msoxltaTIircdJsS', 'n0Wl8s2tHpqnY3G6', 'nINb9kfKVNrZFhgp', 'nifBSWYhebXEWBcm', 'noLFawSfL4xG51kz', 'nq4AeeHMFHFmCjHl', 'nwVG0ld1hzYm1cfW', 'nyXJ7Vqx9CC9zaUc', 'o2LPHMHZm2cyxdWo', 'oMFzVNYfwB8787EQ', 'oQW1edazs9RNntXU', 'oRldxGZyKKCk5r6x', 'oTdHbBKuJer5PA4E', 'odr6AICuazmvf4KZ', 'p3B2yAbKFQKFGZu7', 'pG6SDBl3f6w5ETFZ', 'pROMG7Hq8r8jDJKw', 'paOW9IJ6AGqpaj45', 'pcDd6xTmrx0DGzO7', 'pzETr7KDIvjqMeqh', 'q6zjgF4yqQm7sM3m', 'q7lH9zMKOb4UUQ0s', 'q8AUesKCruMFPLng', 'q8h3Sxwe1aKQwr7i', 'qAfF4vjc4ipGMF9r', 'qErfwW1f1BVojNuB', 'qLAsM04P89Hwzbhl', 'qLwEhZWcZsjQ3vNL', 'qMBQQmXN4YiZXSsm', 'qQmJra9K87T1jXFC', 'qsTf9Bti8mTgywr5', 'qtpAdj0oWts2Y75i', 'r7ir3YdPp0nIhaPw', 'rKzVbgEcKjYgCBtv', 'rLcW2ctSM1dpERkM', 'rfsOMe2VudDAXl3O', 'rp4H5pJTa7wJSk7A', 's28IDBKUKXHqk9yD', 'sLPTLQQfXbd2tP57', 'sMnHngJrTM84Z3Qe', 'sV3vZhD9ejW9o3RU', 'sWVYCoIpt9ZYE51m', 'sX9K8N4FRDKfTEJO', 'sXe2iqnAezdxaSlM', 'sawYdJwaQfTpRrEO', 'sb6H0XxGZGCFcs5P', 'sbRLoaNNWNIBGMfM', 'scTZGPheD0mbRyKY', 'skjRDf4Of8To4nZR', 'slSDkKUM6bSsnGJO', 'spkBD9q4ItBrOoeX', 'syVe0NKvUpKrA4YF', 't1aVuqx1GBBhHjsW', 't6ltJZD0pLAkyiwM', 't78qy0NnYKNTvpfZ', 'tJBAEfHAq8rj9BiX', 'tJTuSsoZPjZKHDAL', 'tXVhMBUinsQlhNjT', 'tn2bZWzv4IXFss4S', 'to9WMYqr51WiJbSu', 'trQe5eMPRmws6XCS', 'tufJDaxmsKYtVNpD', 'u2GmKpt49cHoxrO0', 'uAH8MMShR5bJPPxI', 'udnQeatTPLCMfqaE', 'umLHe043IINRc1CV', 'uqN7JeJrr9aM3pI8', 'utGWhpJzyXyTEwt1', 'uysChF10CJqcf97M', 'vRMEm8wGy9E31061', 'vVaj1wCJFcRV0ZMc', 'veRn1vmHOPgrGPnE', 'vorNAwYueXwXPBt4', 'vwal3jKQzejVObfV', 'vxS3klyteViqy95x', 'vxkSpSkiQYJ7duG1', 'wDSNp60517U0HKDc', 'wFDxzNUskXMHtZea', 'wTJFDFh2U3jhwfn3', 'wb0zaLRZ2Vv166Gc', 'wfnyGrcus1gTyQvk', 'whKg2IDhBi2IKCtC', 'woAgiCzLGCzlX3kY', 'wof8rRYnr5llcF0c', 'wvyfJmj08BUj1fnI', 'wzfJXuFNdztSDF2P', 'x1ARAf3AAJL5tcKp', 'xHncAJqR6Gn3BX7W', 'xXrBXDDjcweCgbDn', 'xYEOjcHbjs8hbYsf', 'xb5vu5PpSOyiKTOf', 'xqsfLVcWYqmFD3ck', 'xvG0aNMWz6ePoiFm', 'xwp4hCvuZaqz1gBh', 'y0Koco40Qky2tPvY', 'yLAsxW8PGM5WlqRt', 'yPkbfC06jLZ9uUhR', 'yTWmHPezrpjRejSz', 'yYC8hQJevpxjp90F', 'yatSlFGxSFYZgWdp', 'ywlRQxdJRhxKvMbt', 'yy3Iun1lrh9WsGsj', 'z73Vmy2diXxp3yGF', 'z9B6NB4pQnZ1ITZK', 'zBqPlEpI7TBOM2z1', 'zEiQLXkxt7n3XO3u', 'zVa0H7MAcfby85B3', 'zhUVL8RjnCjRrWua', 'zl54SNMfCkgFs8kM', 'zv90WTRrFyoZeBMf', 'zwIfjZMibPxKU7kj']
val_df = train_full_df[train_full_df.ID.isin(FROZEN_VAL_IDS)].reset_index(drop=True)
train_df = train_full_df[~train_full_df.ID.isin(FROZEN_VAL_IDS)].reset_index(drop=True)

train_df["image_path"] = train_df.ID.apply(lambda i: f"{{IMAGE_DIR}}/{{i}}.jpg")
val_df["image_path"] = val_df.ID.apply(lambda i: f"{{IMAGE_DIR}}/{{i}}.jpg")
print("train (real):", len(train_df), " val:", len(val_df))

if USE_STACKMIX and STACKMIX_DIR is not None:
    # Synthetic lines are added to the TRAIN split only -- val must stay 100% real for an
    # honest CER/WER estimate. Each synthetic image's ID already encodes its own source
    # (StackMix crops from train images only), so there is no leakage into val by construction.
    sm_df = pd.read_csv(f"{{STACKMIX_DIR}}/stackmix_train.csv")
    sm_df["image_path"] = sm_df.ID.apply(lambda i: f"{{STACKMIX_DIR}}/images/{{i}}.jpg")
    train_df = pd.concat([train_df, sm_df[["ID", "Target", "image_path"]]], ignore_index=True)
    print(f"added {{len(sm_df)}} StackMix synthetic lines -> train now {{len(train_df)}}")
""")

md("## Preprocessing + augmentation + Dataset")

code("""
def load_and_enhance(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)

def _estimate_text_band(img, low=0.02, high=0.98):
    \"\"\"Bande verticale contenant l'encre, via le profil de projection horizontale.\"\"\"
    _, binary = cv2.threshold(img, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    profile = binary.sum(axis=1).astype(np.float64)
    total = profile.sum()
    if total <= 0:
        return None
    cumulative = np.cumsum(profile) / total
    top = int(np.searchsorted(cumulative, low))
    bottom = int(np.searchsorted(cumulative, high))
    if bottom - top < 1:
        return None
    frac = (bottom - top) / img.shape[0]
    if frac < 0.05 or frac > 0.98:
        return None
    return top, bottom


def normalize_xheight(img, target_height, max_width, margin_ratio=0.08):
    \"\"\"Recadre sur le texte puis redimensionne, pour une échelle de caractères constante.

    Mesuré sur 500 images : en normalisant sur la hauteur de l'IMAGE, la part occupée par le
    texte va de 0.27 à 0.93, si bien qu'après resize à 96px la hauteur effective du corps de
    texte varie de 40px à 78px (1.95x, sigma 24.2%). Cette variabilité ne porte aucune
    information -- elle ne reflète que la marge laissée au découpage des lignes -- mais le
    réseau doit dépenser de la capacité à l'absorber. Recadrer d'abord sur l'encre ramène la
    variabilité à 1.65x (sigma 19.6%) en conservant 94% de la largeur.

    C'est aussi ce qui explique l'échec de h=128 : agrandir uniformément ne rend pas les
    images comparables entre elles.
    \"\"\"
    band = _estimate_text_band(img)
    if band is not None:
        top, bottom = band
        margin = int(round(margin_ratio * (bottom - top)))
        y0, y1 = top - margin, bottom + margin
        pad_top, pad_bottom = max(0, -y0), max(0, y1 - img.shape[0])
        y0, y1 = max(0, y0), min(img.shape[0], y1)
        crop = img[y0:y1, :]
        if pad_top or pad_bottom:
            crop = cv2.copyMakeBorder(crop, pad_top, pad_bottom, 0, 0,
                                       cv2.BORDER_CONSTANT, value=255)
        if crop.shape[0] >= 2:
            img = crop
    return resize_to_height(img, target_height, max_width)


def resize_to_height(img, target_height=64, max_width=2048):
    h, w = img.shape[:2]
    scale = target_height / h
    new_w = min(max_width, max(1, round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (new_w, target_height), interpolation=interp)

def pad_to_width(img, target_width, pad_value=255):
    h, w = img.shape[:2]
    if w >= target_width:
        return img[:, :target_width]
    pad = np.full((h, target_width - w), pad_value, dtype=img.dtype)
    return np.concatenate([img, pad], axis=1)

def augment(img):
    # Reverted to the augmentation that produced the best model so far (val final 0.1068,
    # public 0.8693). A stronger replacement -- shear +/-0.30, elastic warp, erode/dilate,
    # gamma, noise -- was tested and was clearly WORSE (val CER 8.15% -> 9.56%, final
    # 0.1443 -> 0.1692, and still worse after LM decoding: 0.1068 -> 0.1177). The mild
    # rotation below does clip line ends (measured: 6.7% of ink overall, 11.4% at the ends),
    # but empirically it regularises more than it damages at this dataset size.
    h, w = img.shape[:2]
    angle = random.uniform(-2.5, 2.5)
    shear = random.uniform(-0.08, 0.08)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    M[0, 1] += shear
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    if random.random() < 0.5:
        alpha = random.uniform(0.8, 1.2)  # contrast
        beta = random.uniform(-15, 15)    # brightness
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if random.random() < 0.2:
        k = random.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)
    return img

class LineDataset(Dataset):
    def __init__(self, df, image_dir, tokenizer, target_height, max_width, train=False):
        self.df = df.reset_index(drop=True)
        self.image_dir = image_dir
        self.tokenizer = tokenizer
        self.target_height = target_height
        self.max_width = max_width
        self.train = train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        # StackMix rows carry their own image_path (a different source directory); real rows
        # fall back to the standard image_dir/ID.jpg layout.
        path = row.image_path if "image_path" in row and pd.notna(row.image_path) else f"{self.image_dir}/{row.ID}.jpg"
        img = load_and_enhance(path)
        # augment-then-resize, matching the run that produced the current best model exactly,
        # so that input height is the only variable being changed in this experiment
        if self.train:
            img = augment(img)
        if USE_XHEIGHT:
            img = normalize_xheight(img, self.target_height, self.max_width)
        else:
            img = resize_to_height(img, self.target_height, self.max_width)
        img = img.astype(np.float32) / 255.0
        label = self.tokenizer.encode(str(row.Target)) if self.tokenizer is not None and "Target" in row else None
        return img, label, row.ID

def collate_fn(batch):
    imgs, labels, ids = zip(*batch)
    max_w = max(im.shape[1] for im in imgs)
    padded = np.stack([pad_to_width(im, max_w, pad_value=1.0) for im in imgs])
    img_tensor = torch.from_numpy(padded).unsqueeze(1).float()
    if labels[0] is None:
        return img_tensor, None, None, list(ids)
    label_lengths = torch.tensor([len(l) for l in labels], dtype=torch.long)
    flat_labels = torch.tensor([c for l in labels for c in l], dtype=torch.long)
    return img_tensor, flat_labels, label_lengths, list(ids)
""")

md("## Width-bucketed batch sampler (groups similar-width lines together to cut padding waste)")

code("""
class BucketBatchSampler(Sampler):
    def __init__(self, widths, batch_size, shuffle=True):
        self.order = np.argsort(widths)
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __iter__(self):
        batches = [self.order[i:i + self.batch_size].tolist() for i in range(0, len(self.order), self.batch_size)]
        if self.shuffle:
            random.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return math.ceil(len(self.order) / self.batch_size)

def estimate_widths(df, image_dir, target_height):
    widths = []
    has_path = "image_path" in df.columns
    for row in df.itertuples():
        path = row.image_path if has_path and pd.notna(row.image_path) else f"{image_dir}/{row.ID}.jpg"
        with Image.open(path) as im:
            w, h = im.size
        widths.append(round(target_height * w / h))
    return np.array(widths)

train_widths = estimate_widths(train_df, IMAGE_DIR, TARGET_HEIGHT)
val_widths = estimate_widths(val_df, IMAGE_DIR, TARGET_HEIGHT)

train_ds = LineDataset(train_df, IMAGE_DIR, tok, TARGET_HEIGHT, MAX_WIDTH, train=True)
val_ds = LineDataset(val_df, IMAGE_DIR, tok, TARGET_HEIGHT, MAX_WIDTH, train=False)

train_loader = DataLoader(train_ds, batch_sampler=BucketBatchSampler(train_widths, BATCH_SIZE, shuffle=True),
                           collate_fn=collate_fn, num_workers=2)
val_loader = DataLoader(val_ds, batch_sampler=BucketBatchSampler(val_widths, BATCH_SIZE, shuffle=False),
                         collate_fn=collate_fn, num_workers=2)
print("train batches:", len(train_loader), "val batches:", len(val_loader))
""")

md("## Model: CRNN (CNN -> BiLSTM -> CTC)")

code("""
class CRNN(nn.Module):
    def __init__(self, num_classes, img_height=64, rnn_hidden=256):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(inplace=True), nn.MaxPool2d((2, 1)),
            nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(inplace=True), nn.MaxPool2d((2, 1)),
            nn.Conv2d(512, 512, 2, 1, 0), nn.ReLU(inplace=True),
        )
        cnn_out_h = img_height // 16 - 1
        self.rnn = nn.LSTM(512 * cnn_out_h, rnn_hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(rnn_hidden * 2, num_classes)

    def forward(self, x):
        feat = self.cnn(x)
        b, c, h, w = feat.shape
        feat = feat.permute(0, 3, 1, 2).reshape(b, w, c * h)
        rnn_out, _ = self.rnn(feat)
        logits = self.fc(rnn_out)
        return logits.permute(1, 0, 2)  # (T, B, C)

model = CRNN(num_classes=tok.num_classes, img_height=TARGET_HEIGHT).to(DEVICE)
print(sum(p.numel() for p in model.parameters()) / 1e6, "M params")
""")

md("## CER / WER (Levenshtein) — mirrors the competition's weighting")

code("""
def edit_distance(a, b):
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, m + 1):
            cur = dp[j]
            dp[j] = prev if a[i - 1] == b[j - 1] else 1 + min(prev, dp[j - 1], dp[j])
            prev = cur
    return dp[m]

def cer(pred, ref):
    if len(ref) == 0:
        return 0.0 if len(pred) == 0 else 1.0
    return edit_distance(list(pred), list(ref)) / len(ref)

def wer(pred, ref):
    ref_words = ref.split()
    if len(ref_words) == 0:
        return 0.0 if len(pred.split()) == 0 else 1.0
    return edit_distance(pred.split(), ref_words) / len(ref_words)

def corpus_cer_wer(preds, refs):
    cers = [cer(p, r) for p, r in zip(preds, refs)]
    wers = [wer(p, r) for p, r in zip(preds, refs)]
    return sum(cers) / len(cers), sum(wers) / len(wers)
""")

md("## Train")

code("""
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)
scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE.type == "cuda"))

WARMUP_STEPS = 300
global_step = 0

val_target_by_id = dict(zip(val_df.ID, val_df.Target.astype(str)))

def run_validation():
    # NOTE: val_loader iterates in width-bucketed order (not val_df row order), so
    # predictions must be matched back to references by ID, not by position.
    model.eval()
    preds, refs = [], []
    with torch.no_grad():
        for imgs, flat_labels, label_lengths, ids in val_loader:
            imgs = imgs.to(DEVICE)
            logits = model(imgs)
            batch_preds = logits.argmax(2).permute(1, 0).cpu().tolist()
            decoded = [tok.decode_greedy(p) for p in batch_preds]
            for _id, pred in zip(ids, decoded):
                preds.append(pred)
                refs.append(val_target_by_id[_id])
    c, w = corpus_cer_wer(preds, refs)
    return c, w

best_cer = float("inf")
patience_left = PATIENCE
history = []

for epoch in range(1, EPOCHS + 1):
    model.train()
    t0 = time.time()
    total_loss = 0.0
    for imgs, flat_labels, label_lengths, ids in train_loader:
        imgs = imgs.to(DEVICE)
        flat_labels = flat_labels.to(DEVICE)

        global_step += 1
        if global_step <= WARMUP_STEPS:
            for g in optimizer.param_groups:
                g["lr"] = LR * global_step / WARMUP_STEPS

        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=(DEVICE.type == "cuda")):
            logits = model(imgs)
        # CTCLoss is numerically unstable under fp16 autocast (a known cause of collapse
        # to a degenerate near-constant output) -- compute it in fp32 outside the autocast region.
        logits = logits.float()
        input_lengths = torch.full((imgs.shape[0],), logits.shape[0], dtype=torch.long)
        log_probs = torch.log_softmax(logits, dim=2)
        loss = ctc_loss(log_probs, flat_labels, input_lengths, label_lengths)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()

    val_cer, val_wer = run_validation()
    final_score = 0.7 * val_cer + 0.3 * val_wer
    if global_step > WARMUP_STEPS:
        scheduler.step(val_cer)
    dt = time.time() - t0
    print(f"epoch {epoch:02d}  train_loss {total_loss/len(train_loader):.4f}  "
          f"val_CER {val_cer:.4f}  val_WER {val_wer:.4f}  final {final_score:.4f}  ({dt:.0f}s)")
    history.append({"epoch": epoch, "train_loss": total_loss/len(train_loader),
                     "val_cer": val_cer, "val_wer": val_wer, "final": final_score})

    if val_cer < best_cer:
        best_cer = val_cer
        patience_left = PATIENCE
        torch.save(model.state_dict(), f"{OUT_DIR}/best_crnn.pt")
        print(f"  -> new best, saved (CER {best_cer:.4f})")
    else:
        patience_left -= 1
        if patience_left <= 0:
            print("early stopping")
            break

pd.DataFrame(history).to_csv(f"{OUT_DIR}/training_history.csv", index=False)
""")

md("## Inference on Test.csv -> submission.csv")

code("""
model.load_state_dict(torch.load(f"{OUT_DIR}/best_crnn.pt", map_location=DEVICE))
model.eval()

test_df = pd.read_csv(f"{DATA_DIR}/Test.csv")
test_df.columns = [c.strip().lstrip("\\ufeff") for c in test_df.columns]
test_widths = estimate_widths(test_df, IMAGE_DIR, TARGET_HEIGHT)
test_ds = LineDataset(test_df, IMAGE_DIR, None, TARGET_HEIGHT, MAX_WIDTH, train=False)
test_loader = DataLoader(test_ds, batch_sampler=BucketBatchSampler(test_widths, BATCH_SIZE, shuffle=False),
                          collate_fn=collate_fn, num_workers=2)

all_ids, all_preds = [], []
with torch.no_grad():
    for imgs, _, _, ids in test_loader:
        imgs = imgs.to(DEVICE)
        logits = model(imgs)
        batch_preds = logits.argmax(2).permute(1, 0).cpu().tolist()
        decoded = [tok.decode_greedy(p) for p in batch_preds]
        all_ids.extend(ids)
        all_preds.extend(decoded)

sub = pd.DataFrame({"ID": all_ids, "Target": all_preds})
sample_sub = pd.read_csv(f"{DATA_DIR}/SampleSubmission.csv")
sub = sample_sub[["ID"]].merge(sub, on="ID", how="left")
sub["Target"] = sub["Target"].fillna("")
sub.to_csv(f"{OUT_DIR}/submission.csv", index=False)
print(sub.shape, "rows written")
sub.head(10)
""")

md("""
## Dump per-frame logits (val + test)

Saved so that LM beam-search decoding and any ensembling can be done offline on CPU,
without spending another GPU run. Batch size 1 so each sample's logits have its true
length and carry no batch padding.
""")

code("""
def dump_logits(ids, out_path):
    store = {}
    t0 = time.time()
    model.eval()
    with torch.no_grad():
        for i, image_id in enumerate(ids):
            img = load_and_enhance(f"{IMAGE_DIR}/{image_id}.jpg")
            img = (normalize_xheight(img, TARGET_HEIGHT, MAX_WIDTH) if USE_XHEIGHT
                   else resize_to_height(img, TARGET_HEIGHT, MAX_WIDTH)).astype(np.float32) / 255.0
            x = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float().to(DEVICE)
            store[image_id] = model(x)[:, 0, :].cpu().numpy().astype(np.float16)
            if (i + 1) % 500 == 0:
                print(f"  {i+1}/{len(ids)} ({time.time()-t0:.0f}s)")
    np.savez_compressed(out_path, **store)
    print(f"wrote {out_path} ({len(store)} samples, {os.path.getsize(out_path)/1e6:.1f} MB)")

dump_logits(val_df.ID.tolist(), f"{OUT_DIR}/val_logits.npz")
dump_logits(test_df.ID.tolist(), f"{OUT_DIR}/test_logits.npz")
print("done")
""")

nb = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "train_crnn.ipynb"
out_path.parent.mkdir(exist_ok=True)
out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out_path)
