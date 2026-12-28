"""Regenera la evidencia T+G+J con un LLM abierto servido por vLLM (offline, una GPU).

Modos (ver common.messages_for):
  codebook   5 llamadas por mensaje con el prompt completo de cada especialista
  ft_intent  5 llamadas por mensaje con el modelo afinado (LoRA), sin codebook
  ft_joint   1 llamada por mensaje con el modelo afinado, devuelve los 5 juicios

La salida tiene las mismas columnas que los CSV de GPT-4o (pred_/target_group_/main_type_/
justification_/confidence_<intent>), así que entra directo al Longformer. Además guarda la
salida cruda, los tokens de prompt y de salida por mensaje, y un .stats.json con tiempos
para la tabla de costo de inferencia.

Se procesa por bloques de filas y cada bloque queda en disco: si el job se corta, al
relanzarlo se retoma desde el último bloque terminado.

  python enrich_vllm.py --model Qwen/Qwen3.5-9B --mode codebook \
      --input $RX/data/gpt4o/PLEAD/PLEAD_Test_meta_cot_one_shot_full.csv \
      --output $RX/data/qwen35_9b/plead_test.csv
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time

import pandas as pd

from common import INTENTS, KEEP_COLS, flatten_judgment, intent_schema, joint_schema, messages_for


def build_llm(args):
    from transformers import AutoConfig
    from vllm import LLM

    kw = dict(model=args.model, dtype="bfloat16", max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_mem, enable_prefix_caching=True, seed=0,
              tensor_parallel_size=args.tp)
    archs = AutoConfig.from_pretrained(args.model).architectures or []
    if any("ConditionalGeneration" in a for a in archs):  # Qwen3.5 es multimodal: sin encoder de imagen
        kw["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    if args.lora:
        kw.update(enable_lora=True, max_lora_rank=args.max_lora_rank, max_loras=1)
    return LLM(**kw)


def run_chunk(llm, args, texts: list[str]):
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    lora_req = None
    if args.lora:
        from vllm.lora.request import LoRARequest
        lora_req = LoRARequest("student", 1, args.lora)

    convs, params, keys = [], [], []
    for r, text in enumerate(texts):
        if args.mode == "ft_joint":
            convs.append(messages_for("ft_joint", text))
            params.append(SamplingParams(temperature=0.0, max_tokens=args.max_tokens * 5,
                                         structured_outputs=StructuredOutputsParams(json=joint_schema())))
            keys.append((r, None))
        else:
            for intent in INTENTS:
                convs.append(messages_for(args.mode, text, intent))
                params.append(SamplingParams(temperature=0.0, max_tokens=args.max_tokens,
                                             structured_outputs=StructuredOutputsParams(json=intent_schema(intent))))
                keys.append((r, intent))

    t0 = time.time()
    outs = llm.chat(convs, params, use_tqdm=False, lora_request=lora_req,
                    chat_template_kwargs={"enable_thinking": False})
    wall = time.time() - t0

    rows = [dict() for _ in texts]
    n_prompt = [0] * len(texts)
    n_out = [0] * len(texts)
    fails = 0
    for (r, intent), o in zip(keys, outs):
        raw = o.outputs[0].text
        n_prompt[r] += len(o.prompt_token_ids)
        n_out[r] += len(o.outputs[0].token_ids)
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            obj, fails = None, fails + 1
        if intent is None:  # modo conjunto: un objeto con los cinco juicios
            rows[r]["raw_joint"] = raw
            for i in INTENTS:
                rows[r].update(flatten_judgment(i, (obj or {}).get(i)))
        else:
            rows[r][f"raw_{intent}"] = raw
            rows[r].update(flatten_judgment(intent, obj))
    for r in range(len(texts)):
        rows[r]["n_prompt_tokens"] = n_prompt[r]
        rows[r]["n_output_tokens"] = n_out[r]
    return pd.DataFrame(rows), {"wall_s": wall, "calls": len(convs), "parse_failures": fails,
                                "prompt_tokens": sum(n_prompt), "output_tokens": sum(n_out)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", required=True, choices=["codebook", "ft_intent", "ft_joint"])
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--lora", default=None, help="Adaptador LoRA (modos ft_*).")
    ap.add_argument("--max_lora_rank", type=int, default=16)
    ap.add_argument("--n_rows", type=int, default=None, help="Solo las primeras N filas (pruebas).")
    ap.add_argument("--chunk_rows", type=int, default=2000)
    ap.add_argument("--max_tokens", type=int, default=400, help="Por juicio; el modo conjunto usa 5x.")
    ap.add_argument("--max_model_len", type=int, default=6144)
    ap.add_argument("--gpu_mem", type=float, default=0.88)
    ap.add_argument("--tp", type=int, default=1, help="GPUs para tensor parallel (modelos grandes).")
    args = ap.parse_args()

    if args.mode.startswith("ft_") and not args.lora:
        ap.error("los modos ft_* requieren --lora")

    src = pd.read_csv(args.input)
    if args.n_rows:
        src = src.head(args.n_rows)
    src = src[[c for c in KEEP_COLS if c in src.columns]].reset_index(drop=True)

    parts_dir = args.output + ".parts"
    os.makedirs(parts_dir, exist_ok=True)
    llm = None
    starts = list(range(0, len(src), args.chunk_rows))
    for k, s in enumerate(starts):
        part = os.path.join(parts_dir, f"part_{k:05d}.csv")
        if os.path.exists(part):
            continue
        if llm is None:
            llm = build_llm(args)
        chunk = src.iloc[s:s + args.chunk_rows].reset_index(drop=True)
        out, st = run_chunk(llm, args, chunk["text"].astype(str).tolist())
        pd.concat([chunk, out], axis=1).to_csv(part + ".tmp", index=False)
        os.replace(part + ".tmp", part)
        with open(os.path.join(parts_dir, f"part_{k:05d}.json"), "w") as f:
            json.dump({**st, "rows": len(chunk)}, f)
        print(f"[{time.strftime('%H:%M:%S')}] bloque {k + 1}/{len(starts)}: {len(chunk)} filas, "
              f"{st['calls']} llamadas, {st['wall_s']:.0f}s, fallas de parseo {st['parse_failures']}", flush=True)

    parts = sorted(glob.glob(os.path.join(parts_dir, "part_*.csv")))
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    df.to_csv(args.output, index=False)

    stats = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(parts_dir, "part_*.json")))]
    tot = {k: sum(s[k] for s in stats) for k in ("wall_s", "calls", "parse_failures", "prompt_tokens",
                                                  "output_tokens", "rows")}
    tot.update(model=args.model, mode=args.mode, lora=args.lora, input=args.input,
               calls_per_message=tot["calls"] / max(tot["rows"], 1),
               prompt_tokens_per_message=tot["prompt_tokens"] / max(tot["rows"], 1),
               output_tokens_per_message=tot["output_tokens"] / max(tot["rows"], 1),
               messages_per_second=tot["rows"] / max(tot["wall_s"], 1e-9))
    with open(args.output + ".stats.json", "w") as f:
        json.dump(tot, f, indent=2)
    missing = df[[f"pred_{i}" for i in INTENTS]].isna().any(axis=1).sum()
    print(f"Guardado {args.output}: {len(df)} filas, {missing} con algún juicio faltante")
    print(json.dumps(tot, indent=2))


if __name__ == "__main__":
    main()
