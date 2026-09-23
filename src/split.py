"""Group-aware train/val split: cluster near-duplicate lines by normalized-text prefix
so the same passage (re-transcribed or overlapping crops) doesn't leak across the split.
"""
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

FROZEN_VAL_IDS_PATH = Path(__file__).resolve().parent.parent / "data" / "frozen_val_ids.csv"


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def make_group_key(text: str, prefix_len: int = 20) -> str:
    return normalize(text)[:prefix_len]


# Confirmed bad labels (image/text mismatch), found via visual inspection: 79tMUVyfIdy3GzkG in
# the original data audit; F8DYDDp2AvW9Dytw via a systematic worst-CER scan against dumped
# train-set logits (image clearly reads "built in Boston in New England..." but is labeled with
# unrelated text). Excluded before splitting so train/val partitions stay identical across
# every pipeline that calls this function -- excluding after would shift the row-index array
# GroupShuffleSplit operates on and silently change the resulting split.
BAD_IDS = {"79tMUVyfIdy3GzkG", "F8DYDDp2AvW9Dytw"}


def split_train_val(train_csv: str, val_frac: float = 0.12, seed: int = 42):
    """Group-aware split. If data/frozen_val_ids.csv exists, val membership comes from that
    fixed ID list instead of a fresh GroupShuffleSplit -- otherwise every unrelated upstream
    change (e.g. adding a BAD_IDS entry) silently shifts GroupShuffleSplit's row-index array
    and produces a genuinely different val set, making before/after comparisons invalid even
    though they look apples-to-apples (same formula, different underlying samples). Caught
    this the hard way: a model that looked better on a post-shift val set scored WORSE on the
    real Zindi test set than the model it was meant to replace.
    """
    df = pd.read_csv(train_csv)
    df = df[~df.ID.isin(BAD_IDS)].reset_index(drop=True)

    if FROZEN_VAL_IDS_PATH.exists():
        frozen_val_ids = set(pd.read_csv(FROZEN_VAL_IDS_PATH).ID)
        val_df = df[df.ID.isin(frozen_val_ids)].reset_index(drop=True)
        train_df = df[~df.ID.isin(frozen_val_ids)].reset_index(drop=True)
        return train_df, val_df

    df["group"] = df["Target"].apply(make_group_key)
    gss = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    train_idx, val_idx = next(gss.split(df, groups=df["group"]))
    train_df, val_df = df.iloc[train_idx].drop(columns="group"), df.iloc[val_idx].drop(columns="group")

    overlap = set(df.iloc[train_idx]["group"]) & set(df.iloc[val_idx]["group"])
    assert not overlap, f"group leakage: {len(overlap)} groups in both splits"
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


if __name__ == "__main__":
    import sys
    raw_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    train_df, val_df = split_train_val(f"{raw_dir}/Train.csv")
    train_df.to_csv(f"{raw_dir}/train_split.csv", index=False)
    val_df.to_csv(f"{raw_dir}/val_split.csv", index=False)
    print(f"train: {len(train_df)}  val: {len(val_df)}")
