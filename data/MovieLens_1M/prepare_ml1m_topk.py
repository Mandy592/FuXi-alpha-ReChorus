# -*- coding: UTF-8 -*-
"""Prepare MovieLens-1M TopK data for ReChorus.

Replicates the TopK split flow of the official ReChorus notebook:
  1. read ratings.dat, keep ratings >= 4 as positive feedback;
  2. iterative 5-core filtering (users / items with >= 5 positive interactions);
  3. chronological split 80% / 10% / 10% by timestamp;
  4. drop val/test users or items absent from the training set;
  5. re-map user / item ids to contiguous ids starting from 1;
  6. sample 99 negative items per val/test interaction (excluding clicked items).

Outputs (next to this script): train.csv, dev.csv, test.csv, item_meta.csv
Run:  python prepare_ml1m_topk.py
"""

import os
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "ml-1m-raw", "ml-1m")
RATING_FILE = os.path.join(RAW, "ratings.dat")
MOVIE_FILE = os.path.join(RAW, "movies.dat")
NEG_ITEMS = 99
MIN_INTER = 5

# 1. read positive interactions (rating >= 4)
rows = []
with open(RATING_FILE, encoding="latin-1") as f:
    for line in f:
        u, i, r, t = line.strip().split("::")
        if float(r) >= 4:
            rows.append((int(u), int(i), int(t)))
df = pd.DataFrame(rows, columns=["user_id", "item_id", "time"])
print("Raw positive interactions:", len(df))

# 2. iterative 5-core filtering
while True:
    uf = df["user_id"].value_counts()
    iff = df["item_id"].value_counts()
    keep_u = uf[uf >= MIN_INTER].index
    keep_i = iff[iff >= MIN_INTER].index
    new = df[df["user_id"].isin(keep_u) & df["item_id"].isin(keep_i)]
    if len(new) == len(df):
        break
    df = new.reset_index(drop=True)
print("After 5-core:", len(df), "users:", df.user_id.nunique(), "items:", df.item_id.nunique())

# 3. chronological split by timestamp quantiles 80% / 90%
df = df.sort_values("time").reset_index(drop=True)
n = len(df)
t1 = df["time"].iloc[int(n * 0.8)]
t2 = df["time"].iloc[int(n * 0.9)]
train = df[df["time"] <= t1].copy()
val = df[(df["time"] > t1) & (df["time"] <= t2)].copy()
test = df[df["time"] > t2].copy()

# 4. keep only train users / items in val & test
train_u, train_i = set(train["user_id"]), set(train["item_id"])
val = val[val["user_id"].isin(train_u) & val["item_id"].isin(train_i)]
test = test[test["user_id"].isin(train_u) & test["item_id"].isin(train_i)]

# 5. contiguous id remapping
all_df = pd.concat([train, val, test])
u_map = {u: k + 1 for k, u in enumerate(sorted(all_df["user_id"].unique()))}
i_map = {i: k + 1 for k, i in enumerate(sorted(all_df["item_id"].unique()))}
for d in (train, val, test):
    d["user_id"] = d["user_id"].map(u_map)
    d["item_id"] = d["item_id"].map(i_map)

# clicked items per user (remapped ids)
clicked = {}
for u, sub in all_df.groupby("user_id"):
    clicked[u_map[u]] = set(sub["item_id"].map(i_map).tolist())
all_items = np.array(sorted(all_df["item_id"].map(i_map).unique()))

# 6. sample negatives
def gen_negatives(data, seed):
    rng = np.random.default_rng(seed)
    negs = []
    for u in data["user_id"].values:
        clicked_u = clicked[u]
        lst = []
        while len(lst) < NEG_ITEMS:
            cand = rng.choice(all_items, size=NEG_ITEMS)
            for c in cand:
                c = int(c)
                if c not in clicked_u and c not in lst:
                    lst.append(c)
                if len(lst) == NEG_ITEMS:
                    break
        negs.append(lst)
    return negs

val["neg_items"] = gen_negatives(val, seed=1)
test["neg_items"] = gen_negatives(test, seed=2)

train.to_csv(os.path.join(BASE, "train.csv"), sep="\t", index=False)
val.to_csv(os.path.join(BASE, "dev.csv"), sep="\t", index=False)
test.to_csv(os.path.join(BASE, "test.csv"), sep="\t", index=False)

# item metadata (genre / title ids) for completeness
movies = pd.read_csv(MOVIE_FILE, sep="::", names=["movieId", "title", "genres"],
                     encoding="latin-1", engine="python")
movies = movies[movies["movieId"].isin(i_map.keys())].copy()
movies["item_id"] = movies["movieId"].map(i_map)
genres2id = {g: k + 1 for k, g in enumerate(sorted(movies["genres"].unique()))}
title2id = {t: k + 1 for k, t in enumerate(sorted(movies["title"].unique()))}
movies["i_genre_c"] = movies["genres"].map(genres2id)
movies["i_title_c"] = movies["title"].map(title2id)
movies[["item_id", "i_genre_c", "i_title_c"]].to_csv(
    os.path.join(BASE, "item_meta.csv"), sep="\t", index=False)

print("Done. users:", len(u_map), "items:", len(i_map),
      "train:", len(train), "val:", len(val), "test:", len(test))
