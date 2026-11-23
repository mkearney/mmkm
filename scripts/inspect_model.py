"""Print factor loadings + archetype centroids with example teams, to name/rename styles."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mmkm.paths import MODEL
from mmkm.style import StyleModel
from mmkm.cards import feat_label

m = StyleModel.load(MODEL / "style_model.json")
hist = pd.read_parquet(MODEL / "train_table.parquet")
tr = m.transform(hist)
lab = hist["team_name"].str.replace(r" [A-Z][a-z]+$", "", regex=True) + " " + (hist["season"] % 100).astype(str)
for b, s in m.spec["blocks"].items():
    if len(sys.argv) > 1 and b not in sys.argv[1:]:
        continue
    L = np.array(s["loadings"]); S = tr[b]["scores"]
    print(f"\n==================== {b.upper()}  k={s['k']}")
    for i in range(s["k"]):
        o = np.argsort(-np.abs(L[:, i]))[:8]
        print(f"\n F{i} (var {s['var_explained'][i]:.3f})")
        for j in o:
            print(f"    {L[j, i]:+.2f}  {feat_label(s['cols'][j])}")
        hi = np.argsort(-S[:, i])[:7]; lo = np.argsort(S[:, i])[:7]
        print("   HIGH:", ", ".join(lab.iloc[hi])); print("   LOW: ", ", ".join(lab.iloc[lo]))
    G = np.array(s["gmm"]["means"]); P = tr[b]["membership"]
    for a in range(len(G)):
        top = np.argsort(-P[:, a])[:8]
        print(f"\n ARCH {a} share={s['gmm']['weights'][a]:.2f} centroid={np.round(G[a], 1).tolist()}")
        print("   ", ", ".join(lab.iloc[top]))
