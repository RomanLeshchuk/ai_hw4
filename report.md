# Ukrainian 5th-Grade Math Reasoning with MamayLM-4B

**Author:** Roman Leshchuk | **Final Leaderboard Score:** **`0.99598`** | **Model:** `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0`  
**Final Pipeline:** `hw4_final.ipynb` | **Exploratory LoRA Adapter (HF):** [RomanLeshchuk/mamaylm-4b-math-pal-lora](https://huggingface.co/RomanLeshchuk/mamaylm-4b-math-pal-lora)

> **Scope note:** This report strictly separates **(1) early exploratory experiments** on a reduced split (`val_reduced`, `n = 85`), which guided design choices, from **(2) the final submission pipeline** (`hw4_final.ipynb`), which produced the **`0.99598`** leaderboard result without weight fine-tuning.

---

## 1. Final Solution: Self-Mined RAG + Hardened PAL Voting (`hw4_final.ipynb`)

### 1.1 Data, Setup, and Hardware
From `train.csv` (`1,526` tasks, `29` skills), we created a stratified split: **`train_bank` (`1,297`)** and held-out **`val_df` (`229`, 15%, `random_state=42`)**; `test.csv` has **`3,561`** tasks. All runs used **`INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0`** in `bfloat16` (`local_files_only=True`, `HF_HUB_OFFLINE=1`) on an **NVIDIA GeForce RTX 4090 Laptop GPU (15.99 GB VRAM)** with a 90% memory cap (`8.02–8.79 GB` allocated). `generate_batched` sorted prompts by descending length with left-padding, `EOS_IDS = [eos_token_id, <end_of_turn>]`, and `top_p=0.95` when sampling.

For each skill, `build_skill_profiles` extracted `skill_title`, the last 2 `hints`, and up to 2 unique `typical_errors` explanations **exclusively from `train_bank`**. `SKILL_UKRAINIAN_RULES` added explicit Ukrainian coding rules for all 29 skills.

### 1.2 Hardened Python Execution Sandbox & Normalization
Instead of trusting free-form arithmetic, the model outputs 1–4 lines of Python storing the answer in `ans`. Key engineering safeguards:
- **Restricted sandbox:** blocks `open`, `exec`, `eval`, `compile`, `input`, `breakpoint`, `exit`, `quit`, and replaces `__import__` with a 12-module allowlist (`math`, `cmath`, `fractions`, `decimal`, `statistics`, `itertools`, `functools`, `operator`, `collections`, `re`, `numbers`, `random`). Applies a 1s `SIGALRM` timeout (non-Windows) and normalizes Unicode math symbols (`×`/`·` → `*`, `–`/`—` → `-`, `from fractions import gcd` → `math`).
- **Domain helpers:** `round_half_up`, `dec`, `count_divisible`, `filter_divisible`, `find_divisible_digit`, `max_reduce_divisor`, `mean_exact`, `rect_area`, `rect_perim`, `square_side_from_area`, and `square_side_from_perim`.
- **Canonical formatting (`normalize_answer`):** converts `float` (via `Decimal(str(round(val, 10)))`), `Decimal`, `int`, `Fraction`, and unit-suffixed strings into exact reduced fractions (`num/den`), integers, or terminating decimals (`D-ADD`, `D-SUB`, and comma-containing `D-MUL10`).

### 1.3 Two-Stage Trace Mining & Error-Driven Iteration (Failed Attempt → Fix)
We self-mined verified Python traces from `train_bank` (keeping only snippets whose sandbox output exactly matched ground truth):
- **Initial full mining (`Pass 1 + Pass 2`):** `Pass 1` (greedy, `n=1`, `max_new_tokens=64`, `5:59`) verified `843/1,297` (`65.0%`); `Pass 2` on the remaining `454` tasks (`n=3`, `temp=0.3`, `6:12`) added `89` traces → **`932/1,297` (`71.9%`)**.
- **Diagnostic on 6 weak skills** (`48` unsolved tasks, `0:16`): out of `40` printed failures, **`39` were `InvalidOperation: decimal.ConversionSyntax`** caused by the model wrapping integer expressions or units in `dec(...)` (e.g., `dec('73 - 4 * 5')`, `dec('19 см') * 10`, `dec('10 dm * 10 cm/dm')`), and **`1` was a unit-conversion error** (`U-MASS`: `19 т 8 ц` → `19 * 100 + 8 = 1908` instead of `198`).
- **Targeted fixes:** (1) upgraded `dec()` with an **AST-safe arithmetic evaluator** (`+`, `-`, `*`, `/`, unary `+/-`, `:`→`/`, comma→dot); (2) rewrote `SYSTEM_PROMPT` Rule 3 restricting `dec()` strictly to single decimal fractions; (3) tightened rules for `U-LEN`, `U-MASS` (`1 т = 10 ц`, *not* `100`), `U-TIME`, and `N-DIVTEST`; (4) dropped noisy generic `hints` in `build_clean_zero_shot_prompt` and re-mined the 11 skills below `80%` coverage (`Pass 1` greedy + `Pass 2` `n=4`, `temp=0.35`, `max_new_tokens=96`).

Total coverage jumped from **`932/1,297` (`71.9%`) → `1,264/1,297` (`97.5%`)**, a net gain of **`+332` verified traces (`+25.6 pp`)**. *(Re-running the re-mine cell after saving logged `+0/0` simply because zero skills remained below `80%`.)* Real per-skill gains across all 11 re-mined skills:

| Skill | Initial → Final | Gain | Skill | Initial → Final | Gain | Skill | Initial → Final | Gain |
| :--- | :---: | :---: | :--- | :---: | :---: | :--- | :---: | :---: |
| `N-ORDER` | 2/51 → 51/51 (100%) | **+49** | `WORD-2` | 18/51 → 51/51 (100%) | **+33** | `WORD-1` | 28/50 → 50/50 (100%) | **+22** |
| `U-MASS` | 3/48 → 48/48 (100%) | **+45** | `N-MUL-MULTI` | 20/51 → 51/51 (100%) | **+31** | `EQ-MUL` | 31/47 → 47/47 (100%) | **+16** |
| `N-DIVTEST` | 6/51 → 44/51 (86.3%) | **+38** | `U-TIME` | 15/43 → 43/43 (100%) | **+28** | `N-DIV-MULTI` | 38/49 → 49/49 (100%) | **+11** |
| `U-LEN` | 14/48 → 48/48 (100%) | **+34** | `EQ-ADD-SUB` | 26/51 → 51/51 (100%) | **+25** | *(14 others)* | *already 100%* | *0* |

Only `33` tasks across `5` skills remained unverified: `G-VOL` (`30/36`, `83.3%`), `P-PCT` (`43/50`, `86.0%`), `AVG` (`44/51`, `86.3%`), `N-DIVTEST` (`44/51`, `86.3%`), and `MOTION` (`44/50`, `88.0%`).

### 1.4 Final RAG + PAL Voting Inference & Results
Per-skill `TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))` retrieves the top **`k_shots = 5`** verified examples (excluding self-match by `id`). The model samples **`n_samples = 5`** candidate programs (`temp=0.25`, `max_new_tokens=96`, `batch_size=10`), executes each in the sandbox, and selects the majority vote (with a greedy CoT fallback if all 5 scripts fail).

| Stage (Final Pipeline) | Metric / Score | Exec Failures | Runtime | Key Artifacts |
| :--- | :---: | :---: | :---: | :--- |
| Verified RAG bank (`train_bank`) | **1,264 / 1,297 (97.5%)** | — | 12:11 *(init)* | `verified_df.csv`, `pipeline_config.json`, `skill_retrievers.pkl` |
| Held-out validation (`val_df`, `n=229`) | **1.0000 (229/229)** | **0 / 1,145** | 6:01 | 100% on all 29 skills; 0 CoT fallbacks triggered |
| Test inference (`test.csv`, `n=3,561`) | **`submission.csv` (3,561 rows)** | **4 / 17,805 (0.022%)** | 2:39:35 | No NaNs / commas / spaces; fractions preserved (e.g., `188/5`) |
| **Final Leaderboard** | **`0.99598`** | — | — | Final submission score |

Pipeline artifacts (`save_hf_weights=False`) are persisted via `save_pipeline("saved_math_pal_pipeline")` for fast reload without modifying base model weights.

---

## 2. Earlier Exploratory Experiments *(Not Used in Final Submission)*

Before building `hw4_final.ipynb`, we ran fast exploratory benchmarks on a small subset (`val_reduced`, `n = 85`; `train_reduced`, 3 tasks/skill) comparing 4 prompting strategies and a text-decoder **LoRA SFT** adapter (`r=8`, `lora_alpha=16`, `lora_dropout=0.05`, `AdamW lr=2e-4`, `bs=1`, `grad_accum=8`, `4` epochs, `peak=9.35 GB` VRAM; published at [RomanLeshchuk/mamaylm-4b-math-pal-lora](https://huggingface.co/RomanLeshchuk/mamaylm-4b-math-pal-lora)):

| Exploratory Strategy (`val_reduced`, `n = 85`) | Base `MamayLM-4B` | LoRA SFT (HF) | Fails (Base) | Latency (Base) |
| :--- | :---: | :---: | :---: | :---: |
| `1_ZeroShot_CoT` *(fixed from `42.35%` after `max_toks` 160→384 & regex fix)* | 82.35% | — | 0 / 85 | 4:12 |
| `2_FewShot_CoT` | **90.59%** | — | 0 / 85 | 3:07 |
| `3_ZeroShot_PAL` | 69.41% | **85.88%** *(+16.47 pp)* | 6 / 85 | **1:01** |
| `4_PAL_FewShot_Voting` *(early noisy traces caused negative transfer)* | 65.88% | 81.18% *(+15.30 pp)* | 5 / 85 | 5:44 |

**Why we pivoted:** Early PAL fixed multi-digit arithmetic and number-theory CoT errors (9 tasks, e.g., `139+524`, `655-249`, `GCD(48,112)`, `N-DIVTEST`), while LoRA SFT closed the sandbox-format gap (`+16.47 pp`). However, scaling verified trace mining on the full `train_bank` (`97.5%` coverage), hardening `dec()`, and refining per-skill rules outperformed the exploratory LoRA/CoT runs and reduced execution errors to `0.022%` on `test.csv`.

![Exploratory Experiments Summary (val_reduced only — not the final pipeline)](images/results_summary.png)

*Figure 1 (exploratory only, `val_reduced`, `n=85`): Prompting strategies, LoRA SFT per-sample loss curve (`0.58 → 0.00–0.05`), and base vs. LoRA SFT progression. Final pipeline results (`val_df = 1.0000`, leaderboard = `0.99598`) are reported in Section 1.*

### Failed Attempts & Fixes (Summary)
- **Early CoT truncation & regex bug (`42.35% → 82.35%`):** At `max_toks=160`, `1_ZeroShot_CoT` stopped before `Відповідь:`, and `re.search` captured intermediate digits; raising `max_toks` to `384` and switching to `re.findall(...)[-1]` removed all CoT parse failures (`0/85`).
- **Early PAL sandbox bugs (`P-PCT`, `N-GCD`, `N-LCM` at `0.00`):** `Fraction(float, 1)` threw `TypeError` and missing `lcm`/comma rules broke parsing; adding safe fraction conversion and explicit skill rules lifted `P-PCT` to `1.00` and `N-GCD` to `0.67`.
- **Negative transfer in `4_PAL_FewShot_Voting` (`−3.53 pp` base, `−4.70 pp` LoRA vs. `ZS-PAL`):** Noisy early traces leaked `round_half_up(...)` into `D-SUB` (`0.00`, e.g., `12.81 → 13`), `dec('12,42')` into `F-REDUCE` (`0.00`, denominator `50` vs. `7`), and `dec('8 * 36 // gcd(8, 36)')` into `N-LCM` (`0.33`), while `N-ROUND` (`0.33`) substituted wrong digits (`19700` vs. `622000`) under `temp=0.25`.
- **Initial `hw4_final.ipynb` mining pass (`932/1,297`, `71.9%`):** `39/40` printed diagnostic failures were `InvalidOperation: decimal.ConversionSyntax` from wrapping expressions/units in `dec()`, plus `1` `U-MASS` factor error (`1 т = 10 ц`, not `100`); resolved via AST-safe `dec()` and prompt updates (`1,264/1,297`, `97.5%`; see Section 1.3).

---

## 3. How to Run the Final Pipeline

1. **Install dependencies (CUDA-enabled PyTorch required):**
```bash
git clone [https://github.com/RomanLeshchuk/ai_hw4.git](https://github.com/RomanLeshchuk/ai_hw4.git) && cd ai_hw4
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"
```
   *(If your driver uses another CUDA version, update `--extra-index-url` in `requirements.txt`, e.g., `cu121`/`cu124`/`cu126`/`cu128`.)*

2. **Place data & pre-cache the model** (`hw4_final.ipynb` sets `HF_HUB_OFFLINE=1` and `local_files_only=True`):
- Put `train.csv`, `test.csv`, and `sample_submission.csv` in the working directory.
  - Pre-download once with internet access:
```bash
hf download INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0
```

3. **Execute `hw4_final.ipynb` (NVIDIA GPU, ≥12–16 GB VRAM recommended):**
- Run all cells sequentially to build `verified_df.csv` (`~12 min` initial mining + re-mine), evaluate `val_df` (`~6 min`), persist `saved_math_pal_pipeline/`, and generate `submission.csv` (`~2 h 40 min` at `n_samples=5, batch_size=10`).
  - To skip re-mining when `verified_df.csv` or `saved_math_pal_pipeline/` already exists, set `FORCE_REMINE = False` or call `load_pipeline("saved_math_pal_pipeline")` before running validation/test inference.
