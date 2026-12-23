# Ukrainian 5th-Grade Math Reasoning with MamayLM-4B: Prompting, PAL, and LoRA SFT

**Author:** Roman Leshchuk | **Base model:** `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0` | **LoRA adapter:** [RomanLeshchuk/mamaylm-4b-math-pal-lora](https://huggingface.co/RomanLeshchuk/mamaylm-4b-math-pal-lora)

---

## 1. Methodology

All experiments ran in `bfloat16` under a **16.0 GB VRAM** budget on a held-out validation split **`val_reduced` (`n = 85`)**, strictly separated from the training pool **`train_reduced` (`87`)**.

- **Prompting strategies evaluated (4):**
  1. `1_ZeroShot_CoT`: step-by-step Ukrainian reasoning (`temp=0.0`, `max_toks=384`), concise non-markdown instructions, final answer extracted via last match of `Відповідь:`.
  2. `2_FewShot_CoT`: 2-shot TF-IDF retrieval from `train` prepended to the CoT prompt (`temp=0.0`, `max_toks=384`).
  3. `3_ZeroShot_PAL`: Program-Aided Language — model emits 1–4 lines of Python (`ans = ...`, no `import`/`def`) executed in a restricted sandbox exposing `Fraction` (`safe_frac`), `Decimal`, `dec`, `gcd`, `lcm`, `isqrt`, and `round_half_up` (`temp=0.0`, `max_toks=96`).
  4. `4_PAL_FewShot_Voting`: 2-shot retrieval (`char_wb` 2–4 n-grams) over mined verified traces plus majority voting (`n=5`, `temp=0.25`, `max_toks=96`).
- **Synthetic SFT data & LoRA fine-tuning:** Rejection-sampled Python traces were self-mined on `train_reduced` with base `MamayLM-4B` (`n_samples=4`, `temp=0.3`, `max_toks=96`) and kept only if sandbox execution matched ground truth (`75` traces). **LoRA SFT** targeted text-decoder linear layers (`q/k/v/o/gate/up/down_proj`), excluding `vision_tower` and `multi_modal_projector` via regex: `r=8`, `lora_alpha=16`, `lora_dropout=0.05`, `AdamW` (`lr=2e-4`, `wd=0.01`), `batch_size=1`, `grad_accum=8` (effective batch 8), `4` epochs, grad clip `1.0`, `max_seq_len=480`, gradient checkpointing (`use_reentrant=False`), prompt tokens masked with `-100`.

## 2. Results (`val_reduced`, `n = 85`)

| Model / Strategy | Accuracy | Exec/Parse Fails | Latency | Δ vs Base |
| :--- | :---: | :---: | :---: | :---: |
| Base `MamayLM-4B` — `1_ZeroShot_CoT` | **82.35%** | 0 / 85 | 4:12 | — |
| Base `MamayLM-4B` — `2_FewShot_CoT` | **90.59%** | 0 / 85 | 3:07 | +8.24 pp vs ZS-CoT |
| Base `MamayLM-4B` — `3_ZeroShot_PAL` | 69.41% | 6 / 85 | **1:01** | −12.94 pp vs ZS-CoT |
| Base `MamayLM-4B` — `4_PAL_FewShot_Voting` | 65.88% | 5 / 85 | 5:44 | −16.47 pp vs ZS-CoT |
| **LoRA SFT** — `3_ZeroShot_PAL` | **85.88%** | — | — | **+16.47 pp** vs ZS-PAL |
| **LoRA SFT** — `4_PAL_FewShot_Voting` | **81.18%** | — | — | **+15.30 pp** vs PAL+Vote |

- **VRAM footprint:** Base inference `alloc=8.02 GB / peak=8.24 GB` (`driver_used=9.37/16.0 GB`); LoRA eval `alloc=8.08 GB / peak=9.35 GB` (`driver_used=9.45/16.0 GB`).
- **Key findings:** LoRA SFT strongly closed the sandbox-formatting gap, lifting `ZS-PAL` by **+16.47 pp** (`85.88%`, beating base `ZS-CoT` by `+3.53 pp` with **4.1× faster** single-pass generation than `ZS-CoT`: `1:01` vs `4:12`). `2_FewShot_CoT` (`90.59%`) remained the highest-accuracy single strategy on `val_reduced`, making **hybrid routing** (CoT default + LoRA PAL for exact arithmetic/divisibility/percentages) a promising next step. Per-sample SFT cross-entropy loss peaked near `0.58` early (expected variance at `batch_size=1`) and converged toward `0.00–0.05` over ~300 sample steps.

![Prompting Strategies, LoRA SFT Loss Curve, and Base vs LoRA SFT Accuracy](results_summary.png)

## 3. Per-Skill Accuracy & Error Analysis

Selected skills comparing base `MamayLM-4B` `1_ZeroShot_CoT` vs `4_PAL_FewShot_Voting` (weakest CoT skills first):

| Skill | CoT | PAL | Skill | CoT | PAL | Skill | CoT | PAL |
| :--- | :---: | :---: | :--- | :---: | :---: | :--- | :---: | :---: |
| `D-SUB` | 0.33 | 0.00 | `N-SUB-MULTI` | 0.33 | **1.00** | `U-MASS` | 0.67 | 0.67 |
| `N-DIV-MULTI` | 0.33 | 0.33 | `N-ROUND` | 0.67 | 0.33 | `P-PCT` | 0.67 | **1.00** |
| `N-ADD-MULTI` | 0.33 | **0.67** | `N-GCD` | 0.67 | 0.67 | `F-REDUCE` | 1.00 | 0.00 |
| `N-LCM` | 0.33 | 0.33 | `N-DIVTEST` | 0.67 | 0.67 | `F-MIXED` | 1.00 | 1.00 |

- **CoT errors fixed by PAL (9 tasks total):** multi-digit arithmetic (`N-ADD-MULTI`: `139 + 524`, target `663`, CoT `693`, PAL `663`; `N-SUB-MULTI`: `655 - 249`, target `406`, CoT `411`, PAL `406`; `641 - 638`, target `3`, CoT `2`, PAL `3`), number theory (`N-GCD`: `GCD(48, 112)`, target `16`, CoT `8`, PAL `16`), and divisibility counting (`N-DIVTEST`: count among `250, 317, 243, 612, 948, 352, 420, 729` divisible by 9 — target `3`, CoT `4`, PAL `3`).

## 4. Failed Attempts & Limitations

1. **Initial CoT truncation & regex bug (`42.35%` → `82.35%`):** At `max_toks=160`, CoT responses stopped mid-calculation before `Відповідь:`, and `re.search` captured intermediate digits instead of the final answer. Raising `max_toks` to `384` and using `re.findall(...)[-1]` eliminated all CoT parse failures (`0 / 85`).
2. **Early PAL sandbox errors (`N-LCM`, `N-GCD`, `P-PCT` at `0.00`):** `Fraction(float, 1)` threw `TypeError`, `dec('81,45')` merged comma-separated integers, and `lcm` was missing from `PAL_RULES`. Adding `safe_frac`, explicit `N-LCM`/`N-GCD` rules, and decimal-comma disambiguation lifted `P-PCT` to `1.00` and `N-GCD` to `0.67`.
3. **Negative transfer in `4_PAL_FewShot_Voting`:** Few-shot voting underperformed greedy `3_ZeroShot_PAL` both before (`−3.53 pp`) and after SFT (`−4.70 pp`). Error inspection revealed noisy mined traces leaking `round_half_up(...)` into `D-SUB` (`0.00`) and `dec('12,42')` into `F-REDUCE` (`0.00`), while `temp=0.25` added sampling variance.
