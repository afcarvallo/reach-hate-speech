"""GPT-4o specialist outputs for CAD (and EDOS) through the OpenAI Batch API (same prompts, schemas and temperature as the
latency run; only the transport differs from the corpus construction of DH and PLEAD).

  python cad_batch.py prepare [edos]   # dataset name, default cad; write request chunks (<= 9,000 requests / < 200 MB each)
  python cad_batch.py submit    # upload and create one batch per chunk not yet submitted (stops at the first error)
  python cad_batch.py status    # show state of every batch
  python cad_batch.py collect   # download finished outputs and write <split>_meta.csv in the DH column format
State is kept in data/cad/batch/state.json.
"""

import json
import os
import sys

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reach_prompts import INTENTS, SCHEMAS, SYSTEM_PROMPTS, build_user_prompt  # noqa: E402

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS = sys.argv[2] if len(sys.argv) > 2 else "cad"
DATA = os.path.join(BASE, "data", DS)
SPLITS = [sp for sp in ("test", "train") if os.path.exists(os.path.join(DATA, f"{DS}_{sp}.csv"))]
BDIR = os.path.join(DATA, "batch")
STATE = os.path.join(BDIR, "state.json")
MODEL = "gpt-4o"
CHUNK = 9000


def client():
    load_dotenv(os.path.join(BASE, ".env"))
    return OpenAI(api_key=os.environ["OPENAI_API_KEY"])


def load_state():
    return json.load(open(STATE)) if os.path.exists(STATE) else {"chunks": {}}


def save_state(st):
    json.dump(st, open(STATE, "w"), indent=2)


def prepare():
    os.makedirs(BDIR, exist_ok=True)
    reqs = []
    for sp in SPLITS:
        df = pd.read_csv(os.path.join(DATA, f"{DS}_{sp}.csv"))
        for _, r in df.iterrows():
            for m in INTENTS:
                reqs.append({
                    "custom_id": f"{sp}|{r['id']}|{m}",
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": MODEL,
                        "temperature": 0,
                        "messages": [{"role": "system", "content": SYSTEM_PROMPTS[m]},
                                     {"role": "user", "content": build_user_prompt(str(r["text"]))}],
                        "response_format": {"type": "json_schema", "json_schema": {
                            "name": f"{m}_judgment", "schema": SCHEMAS[m].model_json_schema()}},
                    },
                })
    st = load_state()
    for i in range(0, len(reqs), CHUNK):
        name = f"chunk_{i // CHUNK:02d}.jsonl"
        path = os.path.join(BDIR, name)
        with open(path, "w") as fh:
            for q in reqs[i:i + CHUNK]:
                fh.write(json.dumps(q) + "\n")
        st["chunks"].setdefault(name, {})
        print(name, min(CHUNK, len(reqs) - i), f"{os.path.getsize(path) / 1e6:.0f} MB")
    save_state(st)
    print("total requests", len(reqs))


def submit():
    c, st = client(), load_state()
    for name, info in sorted(st["chunks"].items()):
        if info.get("batch_id"):
            continue
        try:
            fobj = c.files.create(file=open(os.path.join(BDIR, name), "rb"), purpose="batch")
            b = c.batches.create(input_file_id=fobj.id, endpoint="/v1/chat/completions", completion_window="24h",
                                 metadata={"job": f"reach-{DS}", "chunk": name})
        except Exception as exc:  # noqa: BLE001
            print("stopped at", name, "->", str(exc)[:300])
            break
        info.update(file_id=fobj.id, batch_id=b.id)
        save_state(st)
        print("submitted", name, b.id)


def status():
    c, st = client(), load_state()
    for name, info in sorted(st["chunks"].items()):
        if not info.get("batch_id"):
            print(name, "not submitted")
            continue
        b = c.batches.retrieve(info["batch_id"])
        info["status"] = b.status
        info["output_file_id"] = b.output_file_id
        info["error_file_id"] = b.error_file_id
        rc = b.request_counts
        print(name, b.status, f"{rc.completed}/{rc.total} done, {rc.failed} failed",
              (b.errors.data[0].message[:150] if b.errors and b.errors.data else ""))
    save_state(st)


def collect():
    c, st = client(), load_state()
    rows = {}
    for name, info in sorted(st["chunks"].items()):
        if not info.get("output_file_id"):
            print("missing output for", name)
            continue
        out = os.path.join(BDIR, name.replace(".jsonl", "_out.jsonl"))
        if not os.path.exists(out):
            open(out, "wb").write(c.files.content(info["output_file_id"]).read())
        for line in open(out):
            r = json.loads(line)
            sp, eid, m = r["custom_id"].split("|")
            body = (r.get("response") or {}).get("body") or {}
            try:
                j = json.loads(body["choices"][0]["message"]["content"])
            except Exception:  # noqa: BLE001
                j = {}
            d = rows.setdefault((sp, eid), {})
            d[f"{m}_output"] = json.dumps(j)
            d[f"pred_{m}"] = j.get(m)
            d[f"target_group_{m}"] = j.get("target_entity" if m == "support" else "target_group")
            d[f"main_type_{m}"] = j.get("main_type")
            d[f"justification_{m}"] = j.get("justification")
            d[f"confidence_{m}"] = j.get("confidence")
            u = body.get("usage", {})
            d["in_tok"] = d.get("in_tok", 0) + u.get("prompt_tokens", 0)
            d["out_tok"] = d.get("out_tok", 0) + u.get("completion_tokens", 0)
    for sp in SPLITS:
        df = pd.read_csv(os.path.join(DATA, f"{DS}_{sp}.csv"))
        add = pd.DataFrame([{"id": k[1], **v} for k, v in rows.items() if k[0] == sp])
        if add.empty:
            continue
        df = df.merge(add, on="id", how="left")
        ok = df[[f"pred_{m}" for m in INTENTS]].isin(["Yes", "No"]).all(axis=1)
        print(sp, len(df), "complete:", int(ok.sum()), "tokens in/out per msg:",
              round(df.in_tok.mean()), round(df.out_tok.mean()))
        df.to_csv(os.path.join(DATA, f"{DS.upper()}_{sp}_meta_cot_one_shot_full.csv"), index=False)


if __name__ == "__main__":
    {"prepare": prepare, "submit": submit, "status": status, "collect": collect}[sys.argv[1]]()
