"""Per-class F1 (mean of 3 seeds) and share of none posts predicted abusive, CAD and EDOS transfer."""
import os, pandas as pd, numpy as np
from sklearn.metrics import f1_score
RX="${RX}/preds_rev"
for ds,runs in (("edos",["dh2edos","dh2edos_t","plead2edos","plead2edos_t"]),("cad",["cad_tgj","dh2cad","plead2cad","plead2cad_t"])):
  for r in runs:
    inp="t" if r.endswith("_t") else "tgj"
    rows=[]
    for s in (42,43,44):
      d=pd.read_csv(f"{RX}/{ds}/{r}_s{s}__{inp}__{ds.upper()}_test.csv"); y=d["type"].str.lower(); p=d["pred"]
      labs=sorted(set(y))
      f=dict(zip(labs,f1_score(y,p,labels=labs,average=None,zero_division=0)))
      f["none_fp"]=((y=="none")&(p!="none")).mean()/ (y=="none").mean()
      f["abus_recall"]=((y!="none")&(p!="none")).sum()/(y!="none").sum()
      rows.append(f)
    m=pd.DataFrame(rows).mean().round(3).to_dict(); print(ds,r,m)
