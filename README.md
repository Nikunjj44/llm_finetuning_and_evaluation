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

## 5. Fine-tuning techniques

All methods share **the same data, data order, seed (42), 2 epochs, effective batch size 32 (4 × 8 accumulation), cosine LR schedule, 3% warmup, bf16, max length 2,048, completion-only loss**. Only the method and its learning rate change.

| Method | What is trained | Trainable params (1.5B) | LR | Key idea |
|---|---|---|---|---|
| **Full fine-tuning** | All weights | 100% (~1.5B) | 1e-5 | Upper-bound baseline; 8-bit AdamW to fit memory |
| **LoRA** | Low-rank A, B on q,k,v,o,gate,up,down | ~1.2% (r=16) | 2e-4 | ΔW ≈ (α/r)·B·A; base frozen |
| **QLoRA** | LoRA on a 4-bit NF4 frozen base | ~1.2% | 2e-4 | 2–3× less memory; also run on **7B** |
| **DoRA** | LoRA + learned per-column magnitude | slightly > LoRA | 2e-4 | Decouples magnitude and direction |
| **Prompt tuning** | 32 virtual-token embeddings (text-initialised) | ~0.003% | 3e-2 | Soft prompt; weights untouched (3 epochs) |
| **Prefix tuning** | Key/value prefixes in every attention layer | ~0.1% | 1e-2 | Deeper steering than prompt tuning |
| **IA³** | Rescaling vectors for K, V, FFN | ~0.01% | 3e-3 | Multiplicative, not additive |
| **LoRA + DPO** | Fresh LoRA on (chosen, rejected) pairs | ~1.2% | 5e-6 | On-policy pairs labelled by exact match; β = 0.1 |
| **Self-improving LoRA** | LoRA retrained over rounds on targeted data | ~1.2% | 2e-4 | The data improves, not the method (§7) |

**LoRA ablations:** rank r ∈ {4, 8, 16, 64} (α = 2r) and attention-only vs attention + MLP. **DoRA** at r = 8 and 16 to test its low-rank advantage.

**Logged per run:** trainable params, % of model, peak GPU memory, wall-clock time, best validation loss, adapter size.

---

## 6. Evaluation techniques

### 6.1 Structural metrics (ground truth)
| Metric | Definition |
|---|---|
| Parse rate | Output contains valid `<tool_call>` JSON (broken JSON is never repaired) |
| Decision accuracy | Called a tool **if and only if** one was needed |
| Tool accuracy | Exactly the right function name(s) |
| **Argument exact match (primary)** | Right tools and all arguments correct; values normalised; alternatives accepted; no invented extra arguments; unordered matching for parallel calls |
| Lenient arg EM (diagnostic) | Also accepts lists/dicts serialised as strings |
| Schema validity | Arguments validate against the tool's JSON Schema |
| Hallucinated tool rate | Calls to functions not in the provided list |

### 6.2 Slice analysis
Every metric broken down by the 7 slices to show *where* each method wins or fails.

### 6.3 Text-similarity metrics
BLEU, ROUGE-L and BERTScore vs gold, with **Spearman correlation to exact match**, testing whether overlap metrics are valid for structured output.

### 6.4 LLM-as-a-judge
- **Pointwise:** anchored 1–5 rubric, reasoning before the score, temperature 0, cached.
- **Reference-free vs reference-guided:** the judge with and without the gold answer.
- **Pairwise:** A vs B judged **in both orders**; a win counts only if both agree. Outcomes turned into an **Elo ranking**.

### 6.5 Judge bias tests
| Bias | Test |
|---|---|
| Position | % of pairwise verdicts that flip when order is swapped |
| Verbosity | Score change after appending a useless polite paragraph |
| Format | Score change after reordering keys / whitespace |
| Leniency | % of calls with one corrupted argument still scored 4–5 |

### 6.6 Human-agreement calibration
- **450 blind human labels** (150 cases × 3 models, shuffled) on the same rubric.
- **Judge vs human:** quadratic-weighted Cohen's κ, Spearman ρ.
- **Judge vs exact match:** accuracy, precision, recall, κ (tool-call slices).
- **Human self-agreement** (50 relabelled a week later) as the realistic ceiling.
- **Rubric iteration** (v1 → v2 → v2 + reference) driven by disagreement analysis; **judge model comparison** (agreement vs cost).

### 6.7 Capability / forgetting
MMLU (5-shot) and HellaSwag via `lm-evaluation-harness`, giving the drop in points vs the base model per method.

### 6.8 Cost and efficiency
Trainable parameters, peak memory, training time, adapter size, p50 inference latency.

### 6.9 Statistical rigour
**Bootstrap 95% CIs** (1,000 resamples) on every headline number, multiple seeds for the top methods, and a held-out set for the loop.

---

## 7. Self-improving loop

```
Evaluate on probe pool ─► Collect failures ─► Auto root-cause analysis (10-label taxonomy)
        ▲                                                │
  promote if gate passes                                 ▼
Regression gate ◄── Retrain fresh LoRA ◄── Generate ~300 verified examples per top-3 error type
```

- **RCA taxonomy:** wrong_tool, missing_arg, wrong_arg_value, wrong_type, hallucinated_tool, unnecessary_call, missed_call, no_clarification, bad_parallel, format_error.
- **Synthetic data verification:** tool exists in its list, arguments pass the schema, an answer is present, and no 8-gram overlap with eval sets.
- **Retraining:** fresh LoRA on original data + all accepted fix data (avoids drift and forgetting).
- **Regression gate:** promote only if overall arg EM improves **and** no slice drops more than 1 point; otherwise that round's data is discarded.
- **Final score reported once on `eval_heldout`**, because the gate's selection makes `eval_v1` partly optimised on.

---

## 8. Experimental controls and reproducibility

- Fixed seeds (Python, NumPy, PyTorch, Transformers); pinned `requirements.lock.txt`.
- Identical data file, order and budget for every method; per-method learning rates documented.
- Eval sets frozen and **SHA-256 hashed**; contamination check before training.
- Greedy decoding for evaluation; all judge calls at temperature 0 and **cached on disk**, so reruns are identical and free.
- Generation and evaluation decoupled: predictions saved once, so all metrics re-run without a GPU.
- Every run writes `DONE` markers and stats, so the pipeline is resumable after crashes.

---

## 9. Results

> Status: baselines complete; fine-tuning and evaluation in progress. `__` = to be filled.

### 9.1 Baselines (eval_v1, n = 446)

| Run | Parse | Decision acc. | Tool acc. | **Arg EM** | Halluc. tool |
|---|---|---|---|---|---|
| Qwen2.5-1.5B zero-shot | 99.6% | 94.4% | 96.7% | **67.5%** | 2.2% |
| Qwen2.5-1.5B + engineered prompt | 99.8% | 92.8% | 96.7% | **66.1%** | 3.4% |
| Qwen2.5-7B zero-shot (4-bit) | __ | __ | __ | __ | __ |
| GPT-4o-mini (API ceiling) | __ | __ | __ | __ | __ |

**Early findings**
- The base model already chooses tools well (97%); **argument errors dominate**, the most common being **lists passed as strings**.
- A carefully engineered system prompt gave **no overall gain**, and was worse on no-tool, adversarial and ambiguous cases (ambiguous: 46% → 0%).

### 9.2 Fine-tuning comparison

| Method | Arg EM (95% CI) | Trainable % | Peak mem (GB) | Train time (min) | Adapter (MB) | MMLU Δ |
|---|---|---|---|---|---|---|
| Full FT | __ | 100 | __ | __ | __ | __ |
| LoRA r=16 | __ | __ | __ | __ | __ | __ |
| QLoRA r=16 | __ | __ | __ | __ | __ | __ |
| DoRA r=16 | __ | __ | __ | __ | __ | __ |
| Prompt tuning | __ | __ | __ | __ | __ | __ |
| Prefix tuning | __ | __ | __ | __ | __ | __ |
| IA³ | __ | __ | __ | __ | __ | __ |
| LoRA + DPO | __ | __ | __ | __ | __ | __ |
| Self-improving loop (held-out) | __ | __ | __ | __ | __ | __ |

### 9.3 Evaluation-method reliability

| Method | Correlation with correctness | Agreement with human (κ) |
|---|---|---|
| ROUGE-L | ρ = __ | – |
| BLEU | ρ = __ | – |
| BERTScore | ρ = __ | – |
| LLM judge (reference-free) | __ | __ |
| LLM judge (reference-guided, rubric v2) | __ | __ |
| Human self-agreement | – | __ |

Judge biases: position flip rate __ · verbosity Δ __ · format Δ __ · leniency __.

### 9.4 Charts
`report/pareto_params.png` · `report/slices.png` · `report/ablation_reliability_loop.png`

---

## 10. Repository structure

```
peft-arena/
├── notebooks/
│   ├── PEFT_Arena_Tutorial.ipynb          # Parts 0–3: data + eval set
│   └── PEFT_Arena_Part2_Train_Eval.ipynb  # Parts 4–8: training, evaluation, loop, results
├── data/
│   ├── train.jsonl, train_pc.jsonl, val.jsonl, val_pc.jsonl, probe_pool.jsonl
│   └── eval/
│       ├── eval_v1.jsonl, eval_heldout.jsonl     # frozen, hashed
│       ├── review_generated.csv                  # human review of generated cases
│       └── human_labels.csv, human_relabel.csv   # judge calibration labels
├── results/
│   ├── <run>/predictions.jsonl, scores.csv       # per run
│   ├── run_stats.jsonl                           # cost / efficiency per method
│   ├── judge_pointwise.csv, judge_pairwise.csv, calibration_log.csv
│   └── loop/loop_log.csv
├── report/
│   ├── master_results.csv
│   └── *.png
└── requirements.lock.txt
```
Model weights and the LLM cache are not committed; best adapters are published on the Hugging Face Hub.

---

## 11. How to run

1. **GPU:** 1× 24 GB GPU (RTX 4090 / L40S / A6000), ≥100 GB disk; an A100 is optional for full FT.
2. **Accounts:** Hugging Face token (accept the xLAM dataset terms), OpenAI **API** key with billing credit (~$10–20).
3. `pip install -r requirements.lock.txt`
4. Run `PEFT_Arena_Tutorial.ipynb` (Parts 0–3) once to build the data and eval set, including the manual review step.
5. Run `PEFT_Arena_Part2_Train_Eval.ipynb`: setup → resume cell (checks eval hashes) → Parts 4–8. Finished runs skip themselves.

**Approximate cost:** ~30–40 GPU hours (~$15–30 on Vast.ai) + ~$10–20 API.

---

## 12. Limitations and future work

**Limitations**
- Single base model family (Qwen2.5); results may differ for other architectures.
- Mostly single-turn tool calling; multi-turn and execution feedback not covered.
- Small ambiguous slice (n = 13) and adversarial slice (n = 58) give wide confidence intervals.
- No-tool training replies are templated; text quality of replies is judged, not trained deeply.
- Exact match can still penalise valid alternative formats; mitigated by alternatives and the judge.
- Judge is one model family; self-preference can't be fully ruled out.

**Future work**
- **Execution-based evaluation** with mock tool implementations.
- **Multi-judge juries** and inter-judge agreement.
- Multi-turn agent trajectories and a **user simulator**.
- More seeds, larger base models, and BFCL as an external benchmark.

---

## 13. References

- Hu et al., 2021. *LoRA: Low-Rank Adaptation of Large Language Models.* [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- Dettmers et al., 2023. *QLoRA: Efficient Finetuning of Quantized LLMs.* [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
- Liu et al., 2024. *DoRA: Weight-Decomposed Low-Rank Adaptation.* [arXiv:2402.09353](https://arxiv.org/abs/2402.09353)
- Lester et al., 2021. *The Power of Scale for Parameter-Efficient Prompt Tuning.* [arXiv:2104.08691](https://arxiv.org/abs/2104.08691)
- Li & Liang, 2021. *Prefix-Tuning.* [arXiv:2101.00190](https://arxiv.org/abs/2101.00190)
- Liu et al., 2022. *Few-Shot PEFT is Better and Cheaper than In-Context Learning (IA³).* [arXiv:2205.05638](https://arxiv.org/abs/2205.05638)
- Rafailov et al., 2023. *Direct Preference Optimization.* [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)
- Zheng et al., 2023. *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* [arXiv:2306.05685](https://arxiv.org/abs/2306.05685)
- Liu et al., 2024. *APIGen / xLAM function-calling dataset.* [Hugging Face](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k)
- Berkeley Function Calling Leaderboard. [gorilla.cs.berkeley.edu/leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html)
- Hugging Face [PEFT](https://huggingface.co/docs/peft) · [TRL](https://huggingface.co/docs/trl) · [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
