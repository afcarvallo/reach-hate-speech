"""Piezas compartidas por los experimentos de revisión de REACH en el clúster.

- Rutas de datos y salidas (todo vive en $RX = ${RX}).
- Mensajes de chat de los tres modos de generación:
    codebook   -> prompt completo del especialista (mismo texto que usó GPT-4o)
    ft_intent  -> modelo con el codebook internalizado: solo un tag del especialista
    ft_joint   -> modelo con el codebook internalizado: una sola llamada devuelve los 5 juicios
- Esquemas JSON para la decodificación estructurada de vLLM.
- Construcción del texto T+G+J, copiada de reach-hate-speech/src/reach/dataset.py
  para que la entrada del Longformer sea idéntica a la del paper.
"""

from __future__ import annotations

import ast
import json
import os

import pandas as pd

from reach_prompts import INTENTS, LABELS, SYSTEM_PROMPTS, build_user_prompt

RX = os.environ.get("RX", "${RX}")

# Datos originales (enriquecidos con GPT-4o) tal como están en data_paper/DATASETS.
GPT4O_FILES = {
    ("dh", "train"): "DH/DH_Train_meta_cot_one_shot_full.csv",
    ("dh", "test"): "DH/DH_test_meta_cot_one_shot_full.csv",
    ("plead", "train"): "PLEAD/PLEAD_Train_meta_cot_one_shot_full.csv",
    ("plead", "test"): "PLEAD/PLEAD_Test_meta_cot_one_shot_full.csv",
}

LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}

# Columnas que se conservan de los CSV originales al regenerar la evidencia con otro generador.
KEEP_COLS = ["text", "type"] + [f"is_{label}" for label in LABELS]


def enriched_csv(generator: str, dataset: str, split: str) -> str:
    """CSV enriquecido por `generator` ('gpt4o', 'qwen35_9b', 'llama31_8b', 'student_intent', ...)."""
    if generator == "gpt4o":
        return os.path.join(RX, "data", "gpt4o", GPT4O_FILES[(dataset, split)])
    return os.path.join(RX, "data", generator, f"{dataset}_{split}.csv")


def target_key(intent: str) -> str:
    return "target_entity" if intent == "support" else "target_group"


# --------------------------------------------------------------------------
# Mensajes de chat
# --------------------------------------------------------------------------

FT_SYSTEM_INTENT = "REACH specialist: {intent}. Return the JSON judgment."
# Soft prompting: el mismo system genérico para los 5; lo único que distingue al especialista es su prefijo.
SP_SYSTEM = "Return the JSON judgment."
FT_SYSTEM_JOINT = ("REACH specialists: derogation, animosity, dehumanization, threatening, support. "
                   "Return the JSON judgments.")


def messages_for(mode: str, text: str, intent: str | None = None) -> list[dict]:
    user = {"role": "user", "content": build_user_prompt(text)}
    if mode == "codebook":
        return [{"role": "system", "content": SYSTEM_PROMPTS[intent]}, user]
    if mode == "ft_intent":
        return [{"role": "system", "content": FT_SYSTEM_INTENT.format(intent=intent)}, user]
    if mode == "ft_joint":
        return [{"role": "system", "content": FT_SYSTEM_JOINT}, user]
    if mode == "soft_prompt":
        return [{"role": "system", "content": SP_SYSTEM}, user]
    raise ValueError(mode)


# --------------------------------------------------------------------------
# Esquemas JSON (orden de claves = orden de generación, igual que los prompts:
# veredicto, target, main_type, justificación, confianza)
# --------------------------------------------------------------------------

def _nullable_str() -> dict:
    return {"anyOf": [{"type": "string"}, {"type": "null"}]}


def intent_schema(intent: str) -> dict:
    tk = target_key(intent)
    return {
        "type": "object",
        "properties": {
            intent: {"type": "string", "enum": ["Yes", "No"]},
            tk: _nullable_str(),
            "main_type": _nullable_str(),
            "justification": {"type": "string"},
            "confidence": {"type": "number"},
        },
        "required": [intent, tk, "main_type", "justification", "confidence"],
        "additionalProperties": False,
    }


def joint_schema() -> dict:
    return {
        "type": "object",
        "properties": {i: intent_schema(i) for i in INTENTS},
        "required": list(INTENTS),
        "additionalProperties": False,
    }


def ordered_judgment(intent: str, j: dict) -> dict:
    """Reordena un juicio al orden del esquema (para los objetivos de SFT)."""
    tk = target_key(intent)
    target = j.get(tk, j.get("target_group", j.get("target_entity")))
    return {
        intent: j.get(intent),
        tk: target,
        "main_type": j.get("main_type"),
        "justification": j.get("justification") or "",
        "confidence": j.get("confidence"),
    }


def parse_output_cell(cell) -> dict | None:
    """Las columnas `<intent>_output` de GPT-4o guardan un dict de Python en texto."""
    if not isinstance(cell, str):
        return None
    for loader in (ast.literal_eval, json.loads):
        try:
            obj = loader(cell)
            return obj if isinstance(obj, dict) else None
        except Exception:  # noqa: BLE001
            continue
    return None


def flatten_judgment(intent: str, j: dict | None, max_just: int = 300) -> dict:
    """Mismas columnas que los CSV publicados. La justificación se corta a 300 caracteres,
    el mismo tope que el esquema pydantic usado con GPT-4o."""
    if not j:
        return {f"pred_{intent}": None, f"target_group_{intent}": None, f"main_type_{intent}": None,
                f"justification_{intent}": None, f"confidence_{intent}": None}
    conf = j.get("confidence")
    try:
        conf = min(1.0, max(0.0, float(conf)))
    except (TypeError, ValueError):
        conf = None
    just = j.get("justification")
    return {
        f"pred_{intent}": j.get(intent) == "Yes",
        f"target_group_{intent}": j.get(target_key(intent), j.get("target_group")),
        f"main_type_{intent}": j.get("main_type"),
        f"justification_{intent}": just[:max_just] if isinstance(just, str) else None,
        f"confidence_{intent}": conf,
    }


# --------------------------------------------------------------------------
# Entrada del Longformer (idéntica a reach.dataset.build_tgj_text)
# --------------------------------------------------------------------------

def evidence_lines(row: pd.Series) -> list[str]:
    lines = []
    for intent in INTENTS:
        target = row.get(f"target_group_{intent}")
        justification = row.get(f"justification_{intent}")
        target = "n/a" if pd.isna(target) else str(target)
        justification = "n/a" if pd.isna(justification) else str(justification)
        lines.append(f'[{intent}] target_group="{target}" | justification="{justification}"')
    return lines


def build_tgj_text(row: pd.Series) -> str:
    return "\n".join([str(row["text"]), ""] + evidence_lines(row))


def load_labeled(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["type"] = df["type"].astype(str).str.strip().str.lower()
    df = df[df["type"].isin(LABEL2ID)].reset_index(drop=True)
    if "tgj_text" not in df.columns:  # los CSV de build_multi.py ya traen la entrada armada
        df["tgj_text"] = df.apply(build_tgj_text, axis=1)
    df["plain_text"] = df["text"].astype(str)
    df["label_id"] = df["type"].map(LABEL2ID)
    return df
