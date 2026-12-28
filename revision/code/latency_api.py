"""End-to-end latency, tokens and cost of the REACH specialist stage on unseen messages (R1.2, R3.3).

For each message, the five specialist calls are issued concurrently (as in deployment) and the message latency is
the wall time until the slowest of the five returns. Messages are processed one at a time so that latencies are not
inflated by our own concurrency. Same route and settings as the corpus construction: GPT-4o through OpenRouter,
temperature 0, structured JSON output per specialist schema.

Usage: python latency_api.py --n 500 --out ../results_revision/latency
"""

import argparse
import asyncio
import json
import os
import sys
import time

import pandas as pd
from dotenv import load_dotenv
from openai import AsyncOpenAI

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reach_prompts import INTENTS, SCHEMAS, SYSTEM_PROMPTS, build_user_prompt  # noqa: E402

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROUTES = {"openrouter": ("openai/gpt-4o", "OPENROUTER_API_KEY", "https://openrouter.ai/api/v1"),
          "openai": ("gpt-4o", "OPENAI_API_KEY", None)}
MODEL = None
PRICE_IN, PRICE_OUT, PRICE_CACHED = 2.50, 10.00, 1.25  # US$/1M, OpenAI list price 2026-12-15


def schema_format(intent):
    schema = SCHEMAS[intent].model_json_schema()
    return {"type": "json_schema", "json_schema": {"name": f"{intent}_judgment", "schema": schema}}


async def call(client, intent, text, retries=4):
    delay = 2.0
    for attempt in range(retries):
        t0 = time.perf_counter()
        try:
            r = await client.chat.completions.create(
                model=MODEL,
                temperature=0,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPTS[intent]},
                    {"role": "user", "content": build_user_prompt(text)},
                ],
                response_format=schema_format(intent),
                **({"extra_body": {"usage": {"include": True}}} if "/" in MODEL else {}),
            )
            dt = time.perf_counter() - t0
            u = r.usage
            raw = r.choices[0].message.content
            try:
                verdict = json.loads(raw).get(intent)
            except Exception:  # noqa: BLE001
                verdict = None
            cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", None)
            return {
                "intent": intent,
                "latency_s": dt,
                "in_tok": u.prompt_tokens,
                "out_tok": u.completion_tokens,
                "cached_tok": cached,
                "cost_usd": getattr(u, "cost", None) if not isinstance(u, dict) else u.get("cost"),
                "model_snapshot": r.model,
                "verdict": verdict,
                "attempts": attempt + 1,
                "ok": verdict in ("Yes", "No"),
            }
        except Exception as exc:  # noqa: BLE001
            if attempt == retries - 1:
                return {"intent": intent, "latency_s": None, "ok": False, "error": str(exc)[:200]}
            await asyncio.sleep(delay)
            delay *= 2


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--route", choices=list(ROUTES), default="openai")
    ap.add_argument("--out", default=os.path.join(BASE, "results_revision", "latency"))
    args = ap.parse_args()

    load_dotenv(os.path.join(BASE, ".env"))
    global MODEL
    MODEL, keyvar, base_url = ROUTES[args.route]
    client = AsyncOpenAI(api_key=os.environ[keyvar], base_url=base_url)

    df = pd.read_csv(os.path.join(BASE, "data", "splits", "dh_test.csv"))
    df = df[df["type"].astype(str).str.lower() != "notgiven"]
    df = df.sample(n=args.n, random_state=args.seed).reset_index(drop=True)

    os.makedirs(args.out, exist_ok=True)
    calls_path = os.path.join(args.out, f"calls_n{args.n}.jsonl")
    msgs = []
    with open(calls_path, "w") as fh:
        for i, row in df.iterrows():
            t0 = time.perf_counter()
            res = await asyncio.gather(*(call(client, m, row["text"]) for m in INTENTS))
            wall = time.perf_counter() - t0
            for r in res:
                r["msg"] = i
                r["acl_id"] = row.get("acl.id")
                fh.write(json.dumps(r) + "\n")
            msgs.append({"msg": i, "wall_s": wall, "all_ok": all(r["ok"] for r in res)})
            if (i + 1) % 25 == 0:
                print(f"{i + 1}/{args.n}  median so far {pd.Series([m['wall_s'] for m in msgs]).median():.2f}s",
                      flush=True)
    pd.DataFrame(msgs).to_csv(os.path.join(args.out, f"messages_n{args.n}.csv"), index=False)

    calls = pd.read_json(calls_path, lines=True)
    m = pd.DataFrame(msgs)
    if not m.all_ok.all():
        print("failed messages:", int((~m.all_ok).sum()))
    calls = calls[calls.ok]
    cached = calls.get("cached_tok", pd.Series(0, index=calls.index)).fillna(0)
    calls["list_cost"] = ((calls.in_tok - cached) * PRICE_IN + cached * PRICE_CACHED + calls.out_tok * PRICE_OUT) / 1e6
    summary = {
        "model": MODEL,
        "route": args.route,
        "model_snapshot": str(calls.get("model_snapshot", pd.Series([None])).dropna().unique().tolist()),
        "n_messages": args.n,
        "date": time.strftime("%Y-%m-%d"),
        "msg_latency_median_s": float(m.wall_s.median()),
        "msg_latency_p95_s": float(m.wall_s.quantile(0.95)),
        "msg_latency_mean_s": float(m.wall_s.mean()),
        "call_latency_median_s": float(calls.latency_s.median()),
        "msgs_all_ok": float(m.all_ok.mean()),
        "in_tok_per_msg": float(calls.groupby("msg").in_tok.sum().mean()),
        "out_tok_per_msg": float(calls.groupby("msg").out_tok.sum().mean()),
        "out_tok_per_msg_p95": float(calls.groupby("msg").out_tok.sum().quantile(0.95)),
        "cached_tok_share": float(calls.cached_tok.fillna(0).sum() / calls.in_tok.sum()),
        "list_cost_total_usd": float(calls.list_cost.sum()),
        "list_cost_per_1000_usd": float(calls.list_cost.sum() / m.all_ok.sum() * 1000),
    }
    with open(os.path.join(args.out, f"summary_n{args.n}.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
