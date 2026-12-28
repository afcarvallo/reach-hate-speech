"""CAD (Vidgen et al., NAACL 2021) mapped to the six REACH labels, using the official splits of CAD v1.1.

Mapping (per entry, over all its annotations):
  - only non-abusive primaries (Neutral, CounterSpeech, Slur)          -> none
  - only IdentityDirectedAbuse with one secondary                     -> that intent
      (derogation, animosity, dehumanization, threatening language -> threatening, glorification -> support)
  - any Affiliation- or Person-directed abuse (not in the DH taxonomy) -> excluded
  - several identity-directed secondaries                             -> excluded
Usage: python cad_build.py <dir with cad_v1_1.tsv> <out_dir>
"""

import os
import sys

import pandas as pd

NONAB = {"Neutral", "CounterSpeech", "Slur"}
SEC = {"derogation": "derogation", "animosity": "animosity", "dehumanization": "dehumanization",
       "threatening language": "threatening", "glorification": "support"}


def label(g):
    prim = set(g.annotation_Primary)
    if prim <= NONAB:
        return "none"
    if prim != {"IdentityDirectedAbuse"}:
        return "EXCL_other_abuse"
    sec = {s.split("/")[-1].strip().lower() for s in g.annotation_Secondary}
    return SEC[sec.pop()] if len(sec) == 1 else "EXCL_multi"


def main():
    src, out = sys.argv[1], sys.argv[2]
    f = pd.read_csv(os.path.join(src, "cad_v1_1.tsv"), sep="\t", quoting=3, dtype=str)
    f = f[f.split.isin(["train", "dev", "test"])]
    g = f.groupby("info_id")
    e = pd.DataFrame({
        "id": g.info_id.first(), "text": g.meta_text.first(), "type": g.apply(label),
        "split": g.split.first(), "thread": g["info_thread.id"].first(), "subreddit": g.info_subreddit.first(),
    }).reset_index(drop=True)
    os.makedirs(out, exist_ok=True)
    print(pd.crosstab(e.type, e.split, margins=True))
    e = e[~e.type.str.startswith("EXCL")]
    for sp in ("train", "test"):
        d = e[e.split == sp].reset_index(drop=True)
        d.to_csv(os.path.join(out, f"cad_{sp}.csv"), index=False)
        print(sp, len(d))


if __name__ == "__main__":
    main()
