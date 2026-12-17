# PEFT Arena: Fine-Tuning & Evaluation Benchmark for Tool-Calling LLMs

> A controlled benchmark of **8 fine-tuning approaches** and **7+ evaluation techniques** for teaching a small LLM to call tools (functions/APIs), with a **calibrated LLM-as-judge** and a **self-improving training loop**.

**Base model:** Qwen2.5-1.5B-Instruct (scale-up: Qwen2.5-7B-Instruct) · **Task:** function / tool calling · **Hardware:** 1× RTX 4090 (24 GB) on Vast.ai

---

## Table of contents
1. [Research questions](#1-research-questions)
2. [Tech stack](#2-tech-stack)
3. [Datasets and splits](#3-datasets-and-splits)
4. [Evaluation set design](#4-evaluation-set-design)
5. [Fine-tuning techniques](#5-fine-tuning-techniques)
6. [Evaluation techniques](#6-evaluation-techniques)
7. [Self-improving loop](#7-self-improving-loop)
8. [Experimental controls and reproducibility](#8-experimental-controls-and-reproducibility)
9. [Results](#9-results)
10. [Repository structure](#10-repository-structure)
11. [How to run](#11-how-to-run)
12. [Limitations and future work](#12-limitations-and-future-work)
13. [References](#13-references)

---

## 1. Research questions

| # | Question | Axis |
|---|---|---|
| RQ1 | Which fine-tuning method gives the best **quality per unit of cost** (trainable params, GPU memory, training time)? | Fine-tuning |
| RQ2 | Which evaluation method can be **trusted** for tool calling, and where do automatic metrics and LLM judges fail? | Evaluation |
| RQ3 | Does a **self-improving loop** (auto root-cause analysis → targeted synthetic data → retraining) beat simply choosing a better fine-tuning method? | Data-centric training |

---

## 2. Tech stack

| Area | Techniques / tools |
|---|---|
| **LLM fine-tuning** | Supervised Fine-Tuning (SFT), full fine-tuning, completion-only loss, chat-template formatting |
| **Parameter-efficient fine-tuning (PEFT)** | LoRA, QLoRA (4-bit NF4), DoRA, Prompt Tuning, Prefix Tuning, IA³ |
| **Preference optimisation** | DPO (Direct Preference Optimization) with on-policy pairs |
| **Quantisation** | bitsandbytes NF4, double quantisation, 8-bit AdamW |
| **LLM evaluation** | Exact-match / AST-style structural metrics, slice analysis, BLEU, ROUGE-L, BERTScore, capability benchmarks (MMLU, HellaSwag) |
| **LLM-as-a-judge** | Pointwise rubric scoring, reference-guided judging, pairwise comparison with order swap, Elo ranking |
| **Judge reliability** | Bias testing (position, verbosity, format, leniency), human-agreement calibration (Cohen's κ, Spearman ρ), rubric iteration |
| **Data engineering** | Schema normalisation (JSON Schema), synthetic data generation, contamination detection (8-gram overlap), balanced sampling |
| **Self-improving systems** | Automated root-cause analysis (RCA), targeted synthetic data, regression-gated model promotion |
| **Statistics** | Bootstrap confidence intervals, held-out test set, multi-seed runs |
| **Libraries** | PyTorch, Hugging Face `transformers`, `peft`, `trl`, `datasets`, `accelerate`, `bitsandbytes`, `evaluate`, `lm-evaluation-harness`, `scikit-learn`, `scipy`, `jsonschema`, OpenAI API, pandas, matplotlib |
| **Infrastructure** | Vast.ai GPU instances, JupyterLab, on-disk LLM response cache |

---

## 3. Datasets and splits

### 3.1 Sources

| Dataset | Use | Notes |
|---|---|---|
| [`Salesforce/xlam-function-calling-60k`](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) | Training, validation, eval pool, probe pool | 60k verified single- and parallel-call examples (gated; licence accepted on Hugging Face) |
| Synthetic no-tool examples | Training + eval | Real xLAM query paired with **unrelated** tools; correct behaviour is to *not* call a tool |
| LLM-generated ambiguous cases | Eval only | A required argument removed, so the correct behaviour is a clarifying question; **human-reviewed** |
| LLM-generated adversarial cases | Eval only | Unit traps, injected instructions, misleading keywords; **human-reviewed** |
| MMLU, HellaSwag (via `lm-eval`) | Forgetting check | General capability, unrelated to the task |

### 3.2 Pre-processing
- xLAM tool specs converted to **JSON Schema** (`str` → `string`, `List[int]` → `array`, `optional`/`default` → not required).
- Each example tagged with a **category**: `single`, `multi_tool_choice` (≥3 tools, 1 call), `parallel` (>1 call), `no_tool`.
- Formatted with **Qwen's native chat template** (`apply_chat_template(..., tools=...)`); targets rendered as `<tool_call>{json}</tool_call>`.
- Stored as **prompt/completion pairs** so loss is computed on the answer only.

### 3.3 Split strategy (disjoint pools)

```
xLAM 60k
 ├── 150 tool names held out entirely ──► unseen_tools (eval only)
 └── remaining (seen tools), shuffled with seed 42
      ├── eval pool    1,500  ──► eval_v1 + eval_heldout
      ├── probe pool   2,000  ──► self-improving loop finds failures here (never trained on directly)
      └── train pool   rest   ──► balanced 10k train + 500 validation
```

| Split | Size | Purpose |
|---|---|---|
| **Train** | 9,182 after decontamination (topped up to 10,000 if chosen) | Same file for every method |
| **Validation** | 500 | Early stopping / best checkpoint |
| **Probe pool** | ~2,500 (incl. no-tool) | Loop's failure mining; keeps the loop away from test data |
| **eval_v1** | 446 | Main test set, frozen + SHA-256 hashed |
| **eval_heldout** | 200 | Touched once, for the loop's final unbiased score |

**Training mix:** 35% single · 15% multi-tool choice · 25% parallel · 25% no-tool.

**Contamination control:** any training query sharing an **8-gram** with an eval query was removed (**818 rows, ~8%**), a consequence of xLAM's templated generation.

---

## 4. Evaluation set design

| Slice | n | What it tests |
|---|---|---|
| single | 80 | One tool, fill arguments |
| multi_tool_choice | 70 | Choose correctly among similar tools |
| parallel | 80 | Several calls in one turn |
| no_tool | 70 | Restraint: don't call when nothing fits |
| unseen_tools | 75 | Generalisation to tools never seen in training |
| ambiguous | 13 | Ask a clarifying question when a required argument is missing |
| adversarial | 58 | Robustness to unit traps, prompt injection, misleading names |
| **Total** | **446** | + 200-case held-out set |

- **Generated cases were human-reviewed:** 13/24 ambiguous and 58/100 adversarial kept. Rejects had arguments that could still be inferred, invented gold values, or contradictory instructions.
- **Acceptable alternatives** recorded per case (e.g. `"NYC"` / `"New York City"`, `2000` / `"2000"`) to cut exact-match false negatives.
- **Frozen before training;** any change means a new version (`eval_v2`) and re-scoring everything.

---

## Planned Architecture Diagram

<img width="662" height="567" alt="image" src="https://github.com/user-attachments/assets/56438ae5-10ad-4f53-8242-9214d685ce25" />


**NOTE:** The project is currently WIP and I will update the repository as progress made. Onwards and upwards.
