"""
Generate the T+G+J (Target group + Justification, per intent) enrichment
for a dataset split by calling five independent binary-intent classifier
prompts against an LLM (OpenAI Chat Completions with structured outputs).

For every row and every intent in {derogation, animosity, dehumanization,
threatening, support}, this produces:
    pred_<intent>            bool   - did this specialist flag the intent?
    target_group_<intent>    str    - target group/entity it extracted
    main_type_<intent>       str    - fine-grained subtype
    justification_<intent>   str    - its reasoning
    confidence_<intent>      float  - self-reported confidence in [0, 1]

Input: a CSV with at least a `text` column (and, ideally, the ground-truth
`type` column so downstream training/evaluation has labels).

Output: the same CSV with the 25 enrichment columns above appended,
written incrementally so a long run can be safely resumed.

Usage:
    python -m reach.enrich --input data/dh/DH_test_meta_cot_one_shot_full.csv \
        --output data/dh/DH_test_enriched.csv --model gpt-4o --workers 10
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

from .prompts import INTENTS, SCHEMAS, SYSTEM_PROMPTS, build_user_prompt


def classify_intent(client: OpenAI, model: str, intent: str, text: str, max_retries: int = 5) -> dict:
    schema = SCHEMAS[intent]
    delay = 2.0
    for attempt in range(max_retries):
        try:
            resp = client.beta.chat.completions.parse(
                model=model,
                temperature=0,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPTS[intent]},
                    {"role": "user", "content": build_user_prompt(text)},
                ],
                response_format=schema,
            )
            judgment = resp.choices[0].message.parsed
            return judgment.model_dump()
        except Exception as exc:  # noqa: BLE001
            if attempt == max_retries - 1:
                print(f"  [error] giving up on one ({intent}) sample: {exc}")
                return {}
            time.sleep(delay)
            delay *= 1.7
    return {}


def flatten_judgment(intent: str, judgment: dict) -> dict:
    """Map a parsed judgment dict to the flat `pred_/target_group_/main_type_/
    justification_/confidence_<intent>` columns used by the published
    datasets (the `support` schema uses `target_entity`, unified here to
    `target_group` like the other four intents)."""
    verdict_key = intent  # e.g. judgment["derogation"] == "Yes"/"No"
    target = judgment.get("target_group", judgment.get("target_entity"))
    return {
        f"pred_{intent}": judgment.get(verdict_key) == "Yes",
        f"target_group_{intent}": target,
        f"main_type_{intent}": judgment.get("main_type"),
        f"justification_{intent}": judgment.get("justification"),
        f"confidence_{intent}": judgment.get("confidence"),
    }


def enrich_row(client: OpenAI, model: str, text: str) -> dict:
    out = {}
    for intent in INTENTS:
        judgment = classify_intent(client, model, intent, text)
        out.update(flatten_judgment(intent, judgment))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="CSV with a `text` column.")
    parser.add_argument("--output", required=True, help="Where to write the enriched CSV.")
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--n_samples", type=int, default=None)
    parser.add_argument("--checkpoint_every", type=int, default=200)
    args = parser.parse_args()

    load_dotenv()
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    df = pd.read_csv(args.input)
    if args.n_samples:
        df = df.head(args.n_samples).reset_index(drop=True)

    # Resume support: skip rows already enriched in a previous, interrupted run.
    done_cols = [f"pred_{i}" for i in INTENTS]
    if os.path.exists(args.output):
        prev = pd.read_csv(args.output)
        if all(c in prev.columns for c in done_cols) and len(prev) == len(df):
            df = df.copy()
            for c in prev.columns:
                if c not in df.columns:
                    df[c] = prev[c]
            print(f"Resuming from existing {args.output}")

    todo_idx = [i for i in df.index if not all(c in df.columns and pd.notna(df.loc[i, c]) for c in done_cols)]
    print(f"Enriching {len(todo_idx)}/{len(df)} rows with {args.model} ({len(INTENTS)} intents each)")

    # Pre-create the enrichment columns as `object` dtype so per-cell
    # assignment below doesn't trip pandas' dtype-inference warnings/errors
    # when mixing bool/str/float into a column that started as all-NaN.
    for intent in INTENTS:
        for prefix in ("pred_", "target_group_", "main_type_", "justification_", "confidence_"):
            col = f"{prefix}{intent}"
            if col not in df.columns:
                df[col] = pd.Series([None] * len(df), dtype="object")
            elif df[col].dtype != "object":
                df[col] = df[col].astype("object")

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_idx = {executor.submit(enrich_row, client, args.model, df.loc[i, "text"]): i for i in todo_idx}
        done = 0
        for future in as_completed(future_to_idx):
            i = future_to_idx[future]
            result = future.result()
            for k, v in result.items():
                df.loc[i, k] = v
            done += 1
            if done % args.checkpoint_every == 0 or done == len(todo_idx):
                df.to_csv(args.output, index=False)
                print(f"  {done}/{len(todo_idx)} done (checkpoint saved)")

    df.to_csv(args.output, index=False)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
