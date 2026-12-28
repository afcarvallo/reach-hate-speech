"""Sample for the human assessment (R1.1): 20 test items per corpus and predicted abusive intent (100 per corpus; see
the fill-up below), from the T+G+J
predictions of the revision configuration (seed 42). Each item shows the rationale and group of the specialist for the
predicted intent, as REACH displays it. Fields starting with "_" are never sent to annotators.

Usage: python build_items.py <dir with the seed-42 prediction CSVs and the GPT-4o test CSVs> [--check]
"""

import json
import os
import sys

import pandas as pd

INTENTS = ["animosity", "dehumanization", "derogation", "support", "threatening"]
SRC = {"DH": ("abl_tgj_s42__tgj__DH_test_meta_cot_one_shot_full.csv", "DH_test_meta_cot_one_shot_full.csv"),
       "PLEAD": ("abl_tgj_s42__tgj__PLEAD_Test_meta_cot_one_shot_full.csv", "PLEAD_Test_meta_cot_one_shot_full.csv")}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "items.json")


def items_for(ds, d):
    pred, test = (pd.read_csv(os.path.join(d, f)) for f in SRC[ds])
    assert (pred["text"].astype(str).values == test["text"].astype(str).values).all(), ds
    out = []
    for intent in INTENTS:
        idx = pred.index[pred["pred"] == intent]
        for i in pred.loc[idx].sample(n=min(20, len(idx)), random_state=0).index:
            out.append(item(ds, i, intent, test))
    # an intent with fewer than 20 predictions leaves slots: fill them at random from the other abusive predictions,
    # so that each corpus contributes 100 items
    if len(out) < 100:
        used = {int(x["id"].split("-")[1]) for x in out}
        rest = pred[(pred["pred"] != "none") & ~pred.index.isin(used)]
        for i in rest.sample(n=100 - len(out), random_state=0).index:
            out.append(item(ds, i, pred.loc[i, "pred"], test))
    return out


def item(ds, i, intent, test):
    g = test.loc[i, f"target_group_{intent}"]
    return {"id": f"{ds}-{i}", "dataset": ds, "text": str(test.loc[i, "text"]), "predicted_intent": intent,
            "rationale": str(test.loc[i, f"justification_{intent}"]), "group": "" if pd.isna(g) else str(g),
            "_gold": str(test.loc[i, "type"]).strip().lower(), "_specialist_verdict": str(test.loc[i, f"pred_{intent}"])}


def main():
    d = sys.argv[1]
    items = items_for("DH", d) + items_for("PLEAD", d)
    if "--check" in sys.argv:
        old = {x["id"] for x in json.load(open(OUT))}
        for ds in ("DH", "PLEAD"):
            new = {x["id"] for x in items if x["dataset"] == ds}
            o = {x for x in old if x.startswith(ds)}
            print(ds, "same ids:", len(new & o), "of", len(new))
        return
    json.dump(items, open(OUT, "w"), indent=1, ensure_ascii=False)
    print("wrote", len(items), "items")


if __name__ == "__main__":
    main()
