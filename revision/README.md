# REACH — material for the major revision (IEEE TCSS)

This folder contains the code, configurations, and data added in response to the reviewers.
Section numbers refer to the revised manuscript; "S" numbers refer to its supplementary material.

## Data on the Hugging Face Hub

| Dataset | Content | Used in |
|---|---|---|
| [`afcarvallo/reach-dh`](https://huggingface.co/datasets/afcarvallo/reach-dh) | DH with the five GPT-4o specialist outputs (verdict, group, rationale, confidence) | all results |
| [`afcarvallo/reach-plead`](https://huggingface.co/datasets/afcarvallo/reach-plead) | PLEAD, same format | all results |
| [`afcarvallo/reach-cad`](https://huggingface.co/datasets/afcarvallo/reach-cad) | **New.** CAD test set (4,817 posts), same format | Section V-H, Table VII, S7 |
| [`afcarvallo/reach-edos`](https://huggingface.co/datasets/afcarvallo/reach-edos) | **New.** EDOS test set (3,906 posts), same format | Section V-H, Table VII, S7 |

CAD (Vidgen et al., NAACL 2021) is released under CC BY 4.0 and EDOS (Kirk et al., SemEval 2023) under CC0;
please cite the original datasets.

## Human assessment of the displayed rationales (R1.1, Section V-G, S8)

`human_assessment/` holds the anonymized labels of the 200 assessed items. Annotators are identified only by a
salted hash; no names, free-text comments, or timestamps are included.

- `annotations.csv`: one row per item and annotator (`faithful`: yes / partly / no; `intent_correct` and
  `group_correct`: yes / no).
- `final_labels.csv`: the label of each item after adjudication.

`item_id` is `<corpus>-<row>`, with the row counted from 0 in the test file of `reach-dh` or `reach-plead`, so the message and rationale of each item can be recovered from the
datasets above.

## Code (`code/`)

All scripts read and write under `$RX`; Slurm jobs are in `code/slurm/`. Training uses seeds 42, 43, and 44.

| Script | Purpose | Reviewer comment |
|---|---|---|
| `longformer.py` | Train and predict with the Longformer (inputs T, G, J, T+G+J; 512- and 4,096-token runs) | R3.4, R3.6 |
| `audit.py` | Split-overlap audit, conflicting specialists, verdict classifiers, token counts, per-class intervals | R3.1, R1.3, R3.4, R1.2, R1.5 |
| `final_stats.py`, `final_perclass.py`, `final_confusion.py` | Paired bootstrap and McNemar tests, Table IV, Fig. 2 (three seeds) | R1.6, R3.6 |
| `latency_api.py` | End-to-end latency, tokens, and cost on 500 unseen messages | R1.2, R3.3 |
| `cad_build.py`, `edos_build.py`, `cad_batch.py` | Label mapping for CAD and EDOS; GPT-4o specialists through the Batch API | R1.6, R3.1 |
| `transfer_ext.py`, `edos_perclass.py` | Transfer results on CAD and EDOS (Table VII, S7) | R1.6, R3.1 |
| `enrich_vllm.py`, `build_multi.py`, `build_mix.py` | Open-weight backbones, combined rationales, one backbone per specialist | R1.4, R1.2 |
| `build_sft.py`, `sft_lora.py` | Distilled open-weight specialists (S6) | R1.2 |
| `reach_prompts.py`, `common.py` | Specialist prompts and shared utilities | — |
| `human_eval/` | Annotation and adjudication app, item sampling, and agreement (Cohen's kappa) | R1.1 |

Comments in some scripts are in Spanish.
