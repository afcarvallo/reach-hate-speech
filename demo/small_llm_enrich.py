"""
T+G+J enrichment using a small, ungated, locally-run instruct model
(default: Qwen2.5-1.5B-Instruct) instead of the OpenAI API used by
`reach.enrich` for the paper's actual training data.

Small local models don't offer OpenAI-style guaranteed structured outputs,
so responses are parsed with a best-effort JSON extractor and retried a
couple of times before giving up on a given intent.
"""

from __future__ import annotations

import json
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from reach.enrich import flatten_judgment
from reach.prompts import INTENTS, SYSTEM_PROMPTS, build_user_prompt

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def load_small_llm(model_id: str = DEFAULT_MODEL_ID):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float32 if device == "cpu" else "auto"
    ).to(device)
    model.eval()
    return tokenizer, model, device


def _extract_json(raw: str) -> dict | None:
    match = _JSON_BLOCK.search(raw)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


@torch.no_grad()
def _generate(tokenizer, model, device, system_prompt: str, user_prompt: str,
              max_new_tokens: int = 220) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def classify_intent_small(tokenizer, model, device, intent: str, text: str,
                           max_retries: int = 2) -> dict:
    """Same contract as `reach.enrich.classify_intent`, but for a local model
    with no structured-output guarantee: best-effort JSON parsing + retry."""
    for attempt in range(max_retries):
        raw = _generate(tokenizer, model, device, SYSTEM_PROMPTS[intent], build_user_prompt(text))
        parsed = _extract_json(raw)
        if parsed is not None and intent in parsed:
            return parsed
    return {}


def enrich_text_small(tokenizer, model, device, text: str, progress_cb=None) -> dict:
    """Run all five intent-specialist prompts against the small local model.
    `progress_cb(intent, flattened_dict)` is called after each intent
    finishes, if given, so a UI can stream partial results."""
    out = {}
    for intent in INTENTS:
        judgment = classify_intent_small(tokenizer, model, device, intent, text)
        flat = flatten_judgment(intent, judgment)
        out.update(flat)
        if progress_cb:
            progress_cb(intent, flat)
    return out
