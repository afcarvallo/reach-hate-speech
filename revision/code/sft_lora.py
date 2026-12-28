"""SFT con LoRA para internalizar el codebook (destilación de los especialistas GPT-4o).

La pérdida se calcula solo sobre la respuesta del asistente (el JSON); el prompt queda
enmascarado. El adaptador final queda en <output_dir>/adapter y se sirve con vLLM
(enrich_vllm.py --lora). Retoma desde el último checkpoint si el job se corta.

  python sft_lora.py --data $RX/sft/ft_intent.jsonl --output_dir $RX/models/student_intent
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random

import torch
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer,
                          TrainingArguments)


class ChatSFT(torch.utils.data.Dataset):
    def __init__(self, rows, tok, max_len):
        self.items, self.truncated = [], 0
        for r in rows:
            msgs = r["messages"]
            prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
            full = tok.apply_chat_template(msgs, tokenize=False)
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            f_ids = tok(full, add_special_tokens=False)["input_ids"]
            assert f_ids[:len(p_ids)] == p_ids, "la plantilla de chat no es prefijo-consistente"
            if len(f_ids) > max_len:
                self.truncated += 1
                f_ids = f_ids[:max_len]
            labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
            self.items.append({"input_ids": f_ids, "attention_mask": [1] * len(f_ids), "labels": labels[:len(f_ids)]})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--base_model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--max_examples", type=int, default=None, help="Recorte para pruebas.")
    ap.add_argument("--max_steps", type=int, default=-1, help="Solo para pruebas.")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--eval_frac", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.data)]
    if args.max_examples:
        rows = rows[:args.max_examples]
    random.Random(args.seed).shuffle(rows)
    n_eval = max(1, int(len(rows) * args.eval_frac))

    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token is None:
        tok.pad_token = "<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in tok.get_vocab() else tok.eos_token
    train_ds = ChatSFT(rows[n_eval:], tok, args.max_len)
    eval_ds = ChatSFT(rows[:n_eval], tok, args.max_len)
    lens = sorted(len(x["input_ids"]) for x in train_ds.items)
    print(f"train {len(train_ds)} | eval {len(eval_ds)} | truncados {train_ds.truncated} | "
          f"tokens mediana {lens[len(lens) // 2]} p99 {lens[int(len(lens) * .99)]}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir=args.output_dir, num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr, lr_scheduler_type="cosine",
        warmup_steps=0.03, weight_decay=0.0, bf16=True, logging_steps=25, eval_strategy="steps",
        eval_steps=500, save_strategy="steps", save_steps=500, save_total_limit=2, report_to=[],
        seed=args.seed, dataloader_num_workers=2, remove_unused_columns=False)
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=eval_ds,
                      data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
    ckpts = sorted(glob.glob(os.path.join(args.output_dir, "checkpoint-*")), key=lambda p: int(p.rsplit("-", 1)[1]))
    trainer.train(resume_from_checkpoint=ckpts[-1] if ckpts else None)
    print("eval final:", trainer.evaluate(), flush=True)

    out = os.path.join(args.output_dir, "adapter")
    model.save_pretrained(out)
    tok.save_pretrained(out)
    with open(os.path.join(out, "train_args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    print(f"adaptador guardado en {out}")


if __name__ == "__main__":
    main()
