<h1 align="center">CLRR + LSR</h1>

<h3 align="center">Cross-Layer Residual Rewiring and Latent Semantic Regularization<br>for Endangered-Language Translation: A Case Study on Amis–Mandarin</h3>

<p align="center">
  <a href="#citation"><img src="https://img.shields.io/badge/ACL-Anonymous_Submission-4A6FA5?style=flat-square&amp;labelColor=2B3440" alt="ACL Anonymous Submission"></a>
  <a href="#methodology"><img src="https://img.shields.io/badge/Added_Parameters-0_(Parameter--Neutral)-64829E?style=flat-square&amp;labelColor=2B3440" alt="Zero Added Parameters"></a>
  <a href="#dataset--setup"><img src="https://img.shields.io/badge/Language_Pair-Amis_%E2%86%92_Mandarin-4A6FA5?style=flat-square&amp;labelColor=2B3440" alt="Amis to Mandarin"></a>
  <a href="#quickstart"><img src="https://img.shields.io/badge/Python-3.10+-64829E?style=flat-square&amp;labelColor=2B3440" alt="Python 3.10 or newer"></a>
  <a href="https://colab.research.google.com/github/HeyDunaX/CLRR/blob/main/notebooks/colab_a100_run.ipynb"><img src="https://img.shields.io/badge/Colab-A100_Notebook-4A6FA5?style=flat-square&amp;labelColor=2B3440" alt="Open in Google Colab"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> · <a href="#quickstart">Quickstart</a> · <a href="#methodology">Methodology</a> · <a href="#dataset--setup">Dataset &amp; Setup</a> · <a href="#results">Results</a> · <a href="#findings">Findings</a> · <a href="#reproducibility--extension">Reproducibility &amp; Extension</a> · <a href="#limitations--ethics">Limitations &amp; Ethics</a> · <a href="#citation">Citation</a>
</p>

<p align="center">
  Anonymous ACL Submission
</p>

## Overview

**CLRR + LSR** is a parameter-neutral fine-tuning framework for neural machine translation of morphologically rich, endangered languages. It combines **Cross-Layer Residual Rewiring (CLRR)**—which forwards scaled, stop-gradient hidden states between Transformer blocks to counteract token over-smoothing—with **Latent Semantic Regularization (LSR)**—which aligns pooled source and target sentence representations through a shared encoder. Neither component introduces trainable parameters ($P_{\text{add}} = 0$), and the target-encoding branch of LSR is discarded at inference, preserving the backbone's parameter count and decoding pipeline.

The accompanying case study evaluates this framework on the **5,751-pair Amis–Mandarin parallel corpus** [1] using **mBART-50** [2] and **NLLB-200** [3] as main translation backbones, alongside auxiliary ablations and representation diagnostics on **mT5-small** [4]. Across both translation backbones, encoder rewiring with LSR improves over full fine-tuning by **+0.78 BLEU**, reaches a **+5.03 chrF++** gain on mBART-50 (**+8.81 chrF++** on sentences matching the *ma-* verbal prefix), and outperforms tested PEFT and Middle-Layer Alignment baselines while adding only **2.2%** training time and **< 0.4%** inference latency.

Choose a starting point for your task:

| I want to… | Start here | Output |
| :-- | :-- | :-- |
| Prepare the Amis–Mandarin splits | [Data preparation](#prepare-the-data) | Validated `train.csv`, `validation.csv`, and `test.csv` |
| Run a single CLRR + LSR experiment | [Quickstart](#quickstart) | Trained checkpoint, `metrics.json`, and `test_predictions.csv` |
| Inspect benchmark & ablation scores | [Main results](#results) · [Key findings](#findings) | Translation quality, prefix subsets, and runtime comparisons |
| Reproduce NLLB-200 & PEFT baselines | [Experiment suites](#reproduce-paper-suites) | Matched baseline, Middle-Layer Alignment, BitFit, and LoRA runs |
| Adapt the pipeline or add a method | [Extension guide](#extend-the-codebase) | Custom residual routing, alignment objective, or evaluation metric |

## Quickstart

Requires **Python 3.10+** and a CUDA-capable GPU (Ampere or newer recommended for BF16 and TF32 acceleration; all paper experiments ran on NVIDIA A100-SXM4 40 GB GPUs). If you use Conda, activate your environment (for example `clrr`) before installing the package.

```bash
git clone https://github.com/HeyDunaX/CLRR.git
cd CLRR
python -m pip install -e .

python -m amis_rewire.train \
  --model mbart-large-50 \
  --method clrr-enc-lsr \
  --rewire-distance 2 \
  --rewire-strength 0.1 \
  --lsr-weight 0.1 \
  --data-dir data_processed/amis_mandarin \
  --output-dir outputs/mbart-50 \
  --seed 42 \
  --num-train-epochs 20 \
  --early-stopping-patience 4 \
  --learning-rate 5e-5 \
  --weight-decay 0.01 \
  --warmup-ratio 0.06 \
  --per-device-train-batch-size 16 \
  --per-device-eval-batch-size 16 \
  --gradient-accumulation-steps 8 \
  --num-beams 4 \
  --length-penalty 1.0 \
  --bf16
```

Each run writes `metrics.json` (reporting **BLEU**, **chrF++**, and **chrF++ (Zh)**), `test_predictions.csv`, `training_receipt.json`, and `best_model/` (selected by validation chrF++) to `outputs/<run-name>/`. If you already have a CUDA-matched PyTorch installation, install the remaining dependencies without overwriting PyTorch via `pip install -r requirements-colab.txt && pip install -e . --no-deps`. Legacy CLI aliases (`jepa`, `jepa-clrr-enc`, `--jepa-weight`) remain supported alongside the canonical paper names (`lsr`, `clrr-enc-lsr`, `--lsr-weight`).

<details>
<summary><strong>Run component ablations on mBART-50 or auxiliary experiments on mT5-small</strong></summary>

Switch `--method` to compare standard fine-tuning (`baseline`), Middle-Layer Alignment (`middle-align`), encoder rewiring alone (`clrr-enc`), LSR alone (`lsr`), and stack-placement variants (`clrr-enc-lsr`, `clrr-dec-lsr`, `clrr-both-lsr`). For `mt5-small`, set `--model mt5-small` (defaults to learning rate `3e-4`):

```bash
python -m amis_rewire.train \
  --model mt5-small \
  --method clrr-enc-lsr \
  --rewire-distance 2 \
  --rewire-strength 0.1 \
  --lsr-weight 0.1 \
  --data-dir data_processed/amis_mandarin \
  --output-dir outputs/mt5-small \
  --seed 42 \
  --num-train-epochs 20 \
  --learning-rate 3e-4 \
  --weight-decay 0.01 \
  --warmup-ratio 0.06 \
  --per-device-train-batch-size 16 \
  --gradient-accumulation-steps 8 \
  --num-beams 4 \
  --bf16
```

</details>

<details>
<summary><strong>Run CLRR + LSR and baselines on NLLB-200 or PEFT baselines on mBART-50</strong></summary>

The NLLB-200 trainer (`facebook/nllb-200-distilled-600M`) supports all eight Table 1 configurations (`baseline`, `bitfit`, `lora`, `strong_lora_a`, `strong_lora_b`, `middle_align`, `clrr_dec`, `clrr_enc`):

```bash
python -m nllb_suite.train_nllb \
  --method clrr_enc \
  --data-dir data_processed/amis_mandarin \
  --output-dir outputs/nllb-200 \
  --seed 42 \
  --num-train-epochs 20 \
  --per-device-train-batch-size 16 \
  --gradient-accumulation-steps 8 \
  --num-beams 4 \
  --bf16
```

For mBART-50 PEFT baselines, select any Table 1 preset (`bitfit`, `narrow_lora`, `strong_lora_a`, `strong_lora_b`):

```bash
python -m peft_baselines.train_peft \
  --preset strong_lora_b \
  --data-dir data_processed/amis_mandarin \
  --output-dir outputs/mbart-50 \
  --seed 42 \
  --num-train-epochs 20 \
  --bf16
```

</details>

### Reproduce paper suites

| Artifact / Table | Entry point | Scope |
| :-- | :-- | :-- |
| Tables 1 & 2 (mBART-50) | [`scripts/run_mbart_suite.sh`](scripts/run_mbart_suite.sh) | Full fine-tuning, Middle-Layer Alignment, BitFit, LoRAs, ablations, CLRR-Dec/Enc + LSR |
| Table 1 (NLLB-200) | [`scripts/run_nllb_suite.sh`](scripts/run_nllb_suite.sh) | All 8 NLLB-200 baselines and CLRR + LSR configurations |
| Table 5 & Figure 4 (mT5-small) | [`scripts/run_mt5_suite.sh`](scripts/run_mt5_suite.sh) | Auxiliary stack-placement & ablation runs (`--sweep` adds validation sweeps) |
| Table 3 (Latency profiling) | [`scripts/analysis/benchmark_latency.py`](scripts/analysis/benchmark_latency.py) | Per-sentence batch-size-1 GPU and CPU inference latency on mBART-50 |
| Appendix C.1 (Bootstrap CI) | [`scripts/analysis/evaluate_predictions.py`](scripts/analysis/evaluate_predictions.py) | Corpus BLEU, chrF++, chrF++ (Zh) and 10,000-iteration paired bootstrap test |
| Figure 2 & Appendix G | [`scripts/analysis/eval_prefix_subsets.py`](scripts/analysis/eval_prefix_subsets.py) | Corpus scores across `mi-`, `ma-`, `pa-`, and unmatched prefix subsets |
| Figure 3 & Appendix D.3 | [`scripts/analysis/measure_token_similarity.py`](scripts/analysis/measure_token_similarity.py) | Layer-wise average pairwise token cosine similarity |
| Table 6 & Appendix E | [`scripts/analysis/measure_effective_rank.py`](scripts/analysis/measure_effective_rank.py) | Sentence-level effective rank and leading singular-value variance share |

## Methodology

The training pipeline follows a shared workflow: **Source sequence ($X$) → Inter-block detached residual routing (CLRR) → Shared-encoder masked mean-pooling & cosine alignment (LSR, training only) → Autoregressive decoding ($\mathcal{L}_{\text{NMT}}$)**.

### 1. Cross-Layer Residual Rewiring (CLRR)

In deep Transformer stacks, token representations can undergo over-smoothing across layers [8, 9], attenuating local morphological cues such as Amis voice and causation prefixes. For an $N$-layer stack with input $h'_0 = h_0 \in \mathbb{R}^{L \times D}$, CLRR computes the block output $h_i = \mathrm{Layer}_i(h'_{i-1})$ and injects a scaled, detached copy of the hidden state from $d$ layers below:

$$h'_i = \begin{cases} h_i + \alpha\,\operatorname{sg}(h'_{i-d}), & d \le i \le N, \\ h_i, & 1 \le i < d, \end{cases}$$

where $\alpha \in [0, 1]$ is the rewiring strength, $1 \le d \le N$ is the integer skip distance, and $\operatorname{sg}(\cdot)$ is the stop-gradient operator ($\operatorname{sg}(z) = z$ in the forward pass; $J_{\operatorname{sg}} = 0$ in backpropagation). Defaults are $d = 2$ and $\alpha = 0.1$. Residual additions are attached via PyTorch forward hooks at Transformer block boundaries (`MBartEncoderLayer`, `M2M100EncoderLayer`, `T5Block`), leaving attention, feed-forward, and normalization sublayers untouched across pre- and post-layer-norm architectures.

### 2. Latent Semantic Regularization (LSR)

LSR pairs residual routing with sentence-level bilingual supervision using the same encoder without an external teacher or projection network. Given a parallel pair $(X, Y)$, the shared encoder produces final hidden states $H_X \in \mathbb{R}^{L_X \times D}$ and $H_Y \in \mathbb{R}^{L_Y \times D}$ (with target tokens encoded under `torch.no_grad()` and ignore indices `-100` mapped to `pad_token_id`). Applying masked mean-pooling $\mathrm{Pool}(\cdot)$ over non-padding tokens and $\ell_2$ normalization:

$$z_X = \mathrm{Pool}(H_X), \quad z_Y = \mathrm{Pool}(\operatorname{sg}(H_Y)), \qquad \bar{z}_X = \frac{z_X}{\|z_X\|_2}, \quad \bar{z}_Y = \frac{z_Y}{\|z_Y\|_2},$$

the alignment loss averages per-pair cosine distances over a batch of size $B$ and is combined with standard label-smoothed cross-entropy $\mathcal{L}_{\text{NMT}}$:

$$\mathcal{L}_{\text{align}} = \frac{1}{B}\sum_{b=1}^{B}\bigl(1 - \cos(\bar{z}_X^{(b)}, \bar{z}_Y^{(b)})\bigr), \qquad \mathcal{L} = \mathcal{L}_{\text{NMT}} + \lambda_{\text{align}}\,\mathcal{L}_{\text{align}},$$

with default $\lambda_{\text{align}} = 0.1$. At inference, the target-encoding branch is omitted completely, leaving only the parameter-free residual additions ($P_{\text{add}} = 0$).

### Method configurations

| Configuration | Component(s) | Stack | Added params | CLI `--method` (`amis_rewire` / `nllb_suite`) |
| :-- | :-- | :-- | --: | :-- |
| Standard fine-tuning | $\mathcal{L}_{\text{NMT}}$ only | None | 0 | `baseline` / `baseline` |
| Middle-Layer Alignment [5] | Layer-6 cosine alignment ($\lambda = 0.1$) | None | 0 | `middle-align` / `middle_align` |
| CLRR-Enc | Detached residual routing ($d=2, \alpha=0.1$) | Encoder | 0 | `clrr-enc` / — |
| LSR only | Shared-encoder alignment ($\lambda_{\text{align}}=0.1$) | None | 0 | `lsr` / — |
| CLRR-Dec + LSR (Ours) | CLRR + LSR | Decoder | 0 | `clrr-dec-lsr` / `clrr_dec` |
| CLRR-Enc + LSR (Ours) | CLRR + LSR | Encoder | 0 | `clrr-enc-lsr` / `clrr_enc` |

<details>
<summary><strong>Stop-gradient routing analysis (Appendix F)</strong></summary>

Without stop-gradient detachment, an earlier block state $s_i = \mathrm{vec}(h'_i)$ receives gradients both sequentially and through outgoing skips, yielding $A_d(n) = \sum_{j=0}^{\lfloor n/d \rfloor}\binom{n - j(d-1)}{j}$ block-level paths spanning $n = N - i$ steps (for $d = 2$ and $N = 12$, $A_2(12) = 233$). Applying $\operatorname{sg}(\cdot)$ sets the skip Jacobian to zero so the local backward recurrence simplifies to the sequential backbone path $g_i = J_{i+1}^\top g_{i+1}$ while evaluating block Jacobians $J_{i+1}$ at the rewired forward activations.

</details>

## Dataset & Setup

We study **Amis (Pangcah)**, a Formosan Austronesian language of eastern Taiwan with approximately 30,000 speakers and rich verbal morphology—including prefixes associated with actor voice (*mi-*), patient voice or stative predicates (*ma-*), and causation (*pa-*).

The benchmark uses the **Amis–Mandarin parallel corpus** of Zheng et al. (2022) [1], compiled from example sentences in the online Central Amis dictionary published by the Indigenous Languages Research and Development Foundation.

| Split / Exploratory Test Subset | Pattern / Source | Pairs ($M$) | Role |
| :-- | :-- | --: | :-- |
| Training (`train.csv`) | Zheng et al. (2022) [1] | 4,600 | Model adaptation |
| Validation (`validation.csv`) | Zheng et al. (2022) [1] | 576 | Checkpoint selection (chrF++) |
| Test (`test.csv`) | Zheng et al. (2022) [1] | 575 | Held-out evaluation |
| ↳ *mi-* subset (actor voice) | `\b(mi\|Mi)[a-z']+\b` | 195 | Exploratory prefix analysis |
| ↳ *ma-* subset (patient / stative) | `\b(ma\|Ma)[a-z']+\b` | 246 | Exploratory prefix analysis |
| ↳ *pa-* subset (causative) | `\b(pa\|Pa)[a-z']+\b` | 127 | Exploratory prefix analysis |
| ↳ Unmatched test group | No `mi-`/`ma-`/`pa-` match | 161 | Complement of 414 unique matched sentences |

### Prepare the data

Processed splits are stored under [`data_processed/amis_mandarin/`](data_processed/amis_mandarin/) as UTF-8 CSV files with `source,target` columns (see [`data_processed/README.md`](data_processed/README.md)). To regenerate them from the original `parallel.zip` archive ([Google Drive](https://drive.google.com/drive/folders/1W-glGBpCz9R16Oy-P96jdK7YGSVuvdg2)):

```bash
python scripts/unpack_parallel_data.py \
  --zip-path parallel.zip \
  --output-dir data_processed/amis_mandarin
```

Or convert a single CSV with `amis,chinese,split` columns (schema reference in [`data/amis_chinese.example.csv`](data/amis_chinese.example.csv)):

```bash
python -m amis_rewire.prepare_data \
  --input-csv data/amis_chinese.csv \
  --output-dir data_processed/amis_mandarin \
  --source-col amis --target-col chinese --split-col split
```

### Backbones, protocol, and metrics

| Backbone | Hugging Face Checkpoint | Params | Depth (Enc / Dec) | Vocab | Full-FT LR |
| :-- | :-- | --: | :--: | --: | --: |
| mBART-50 [2] | `facebook/mbart-large-50-many-to-many-mmt` | 611M | 12 / 12 | 250k SP | $5 \times 10^{-5}$ |
| NLLB-200 [3] | `facebook/nllb-200-distilled-600M` | 615M | 12 / 12 | 256k SP | $5 \times 10^{-5}$ |
| mT5-small [4] *(aux.)* | `google/mt5-small` | 300M | 8 / 8 | 250k SP | $3 \times 10^{-4}$ |

- **Optimization:** AdamW ($\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$, weight decay $0.01$), effective batch size **128** (16 per device × 8 gradient-accumulation steps), **20 epochs** (~700–720 update steps), linear warmup ratio **0.06**, BF16 + TF32 on A100 GPUs, fixed seed **42**.
- **Selection & decoding:** Checkpoints selected by epoch-level validation chrF++; test generation uses beam search with width **4** and length penalty **1.0**.
- **Evaluation metrics (SacreBLEU [11], corpus-level 0–100 scale):**
  - **BLEU** [12]: `tokenize="zh"` Chinese character tokenizer.
  - **chrF++** [13]: character 1–6-grams and whitespace-based word 1–2-grams ($\beta = 2$).
  - **chrF++ (Zh)**: chrF++ applied after SacreBLEU's `TokenizerZh` so separated Chinese characters serve as word units; reported explicitly alongside default chrF++ because gain magnitudes depend on word segmentation.
  - **Uncertainty estimation:** Non-parametric paired bootstrap resampling with 10,000 iterations [14].

## Results

### Main translation results (Table 1)

Test-set scores on **Amis → Mandarin** ($M = 575$). **#Trainable** gives updated parameters and their share of the configured model; **#Added** gives newly introduced parameters. **Bold** marks the best result and <ins>underlining</ins> marks the second-best result within each backbone.

| Method | #Trainable | #Added | BLEU ↑ | chrF++ ↑ | chrF++ (Zh) ↑ |
| :-- | --: | --: | --: | --: | --: |
| **mBART-50** *(12 encoder / 12 decoder layers, 611M)* | | | | | |
| BitFit [7] | 336k (0.05%) | 0 | 0.35 | 2.85 | 4.44 |
| Narrow LoRA ($r=8$, $q/v$) [6] | 1.18M (0.19%) | 1.18M | 3.33 | 5.16 | 8.09 |
| Strong LoRA A (all-linear) [6] | 8.65M (1.40%) | 8.65M | 10.42 | 9.80 | 15.21 |
| Strong LoRA B (+ embeddings) [6] | 264.7M (42.73%) | 8.65M | 14.04 | 11.49 | 17.63 |
| Standard fine-tuning | 611M (100%) | 0 | 19.61 | 14.05 | 22.72 |
| Middle-Layer Alignment [5] | 611M (100%) | 0 | 19.72 | 15.53 | 22.81 |
| CLRR-Dec + LSR (Ours) | 611M (100%) | 0 | **20.40** | <ins>16.19</ins> | <ins>23.15</ins> |
| **CLRR-Enc + LSR (Ours)** | 611M (100%) | 0 | <ins>20.39</ins> | **19.08** | **23.59** |
| **NLLB-200** *(12 encoder / 12 decoder layers, 615M)* | | | | | |
| BitFit [7] | 131k (0.02%) | 0 | 1.08 | 2.96 | 5.71 |
| Narrow LoRA ($r=8$, $q/v$) [6] | 1.18M (0.19%) | 1.18M | 3.54 | 4.94 | 9.17 |
| Strong LoRA A (all-linear) [6] | 8.65M (1.39%) | 8.65M | 11.46 | 9.50 | 16.63 |
| Strong LoRA B (+ embeddings) [6] | 271.0M (43.45%) | 8.65M | 9.80 | 8.40 | 14.81 |
| Standard fine-tuning | 615M (100%) | 0 | 13.50 | 10.44 | 18.09 |
| Middle-Layer Alignment [5] | 615M (100%) | 0 | <ins>13.96</ins> | <ins>10.66</ins> | <ins>18.44</ins> |
| CLRR-Dec + LSR (Ours) | 615M (100%) | 0 | 13.42 | 10.46 | 18.03 |
| **CLRR-Enc + LSR (Ours)** | 615M (100%) | 0 | **14.28** | **10.92** | **18.75** |

Under paired bootstrap resampling (10,000 iterations) on mBART-50, the **+5.03 chrF++** gain over standard fine-tuning has a 95% confidence interval of **[−0.19, 13.25]** ($p = 0.12$), reflecting test-set variance from single-seed runs.

### Component ablation on mBART-50 (Table 2)

| Configuration | BLEU ↑ | chrF++ ↑ | chrF++ (Zh) ↑ |
| :-- | --: | --: | --: |
| Standard fine-tuning | 19.61 | 14.05 | 22.72 |
| CLRR-Enc ($\alpha = 0.1, \lambda_{\text{align}} = 0$) | 18.47 | 13.24 | 21.90 |
| LSR only ($\alpha = 0, \lambda_{\text{align}} = 0.1$) | <ins>20.08</ins> | <ins>16.07</ins> | <ins>22.80</ins> |
| **CLRR-Enc + LSR** ($\alpha = 0.1, \lambda_{\text{align}} = 0.1$) | **20.39** | **19.08** | **23.59** |

### Computational costs on mBART-50 (Table 3)

Training wall-clock time for 20 epochs on an NVIDIA A100-SXM4 (40 GB) GPU and per-sentence inference latency at batch size 1 on that GPU and an Intel Xeon CPU.

| Method | Train (min) ↓ | GPU Latency (ms) ↓ | CPU Latency (ms) ↓ |
| :-- | --: | --: | --: |
| BitFit | 27.3 | 34.6 | 312 |
| Narrow LoRA | 57.5 | 34.9 | 315 |
| Strong LoRA A | 93.5 | 35.8 | 324 |
| Strong LoRA B | 95.1 | 35.9 | 325 |
| Standard fine-tuning | 31.8 | 34.6 | 312 |
| Middle-Layer Alignment | 34.1 | 34.8 | 314 |
| **CLRR-Enc + LSR (Ours)** | 32.5 | 34.7 | 313 |

Relative to standard fine-tuning, **CLRR-Enc + LSR** adds **+2.2%** training wall-clock time (32.5 vs. 31.8 min) and **< 0.4%** per-sentence inference latency on both GPU and CPU.

<details>
<summary><strong>Prefix-based subset evaluation and qualitative examples (Figure 2 &amp; Table 4)</strong></summary>

Corpus-level **chrF++** on mBART-50 across overlapping surface-prefix subsets (414 unique matched sentences; 161 unmatched):

| Test Subset | $M$ | Standard Fine-Tuning | CLRR-Enc + LSR (Ours) | Δ chrF++ |
| :-- | --: | --: | --: | --: |
| Full test | 575 | 14.05 | **19.08** | +5.03 |
| *mi-* match (actor voice) | 195 | 14.91 | **15.38** | +0.47 |
| *ma-* match (patient / stative) | 246 | 13.29 | **22.10** | **+8.81** |
| *pa-* match (causative) | 127 | 15.17 | **15.31** | +0.14 |
| No match group | 161 | **15.19** | 14.75 | −0.44 |

Representative Amis → Mandarin test translations illustrating verbal predicate recovery:

| Amis Source (Prefix) | Reference (Mandarin) | Standard Fine-Tuning | CLRR-Enc + LSR (Ours) |
| :-- | :-- | :-- | :-- |
| **Mi**nengneng koya wawa to cudad.<br><sub>*mi-* actor voice; 'look child that book'</sub> | 那個小孩在看書。<br><sub>That child is reading a book.</sub> | 那裡的小孩書。<br><sub>Verb omitted ('child book')</sub> | 那個小孩在看書。<br><sub>Predicate kept ('is reading')</sub> |
| **Ma**futi' ko wawa i sasingalan.<br><sub>*ma-* patient/stative; 'sleep child at window'</sub> | 小孩在窗邊睡著了。<br><sub>The child fell asleep by the window.</sub> | 小孩子窗戶。<br><sub>Predicate omitted ('child window')</sub> | 小孩在窗邊睡覺。<br><sub>Predicate recovered ('sleeping by the window')</sub> |
| **Pa**nanom ko ina to wawa.<br><sub>*pa-* causative; 'water mother child'</sub> | 媽媽給小孩喝水。<br><sub>Mother gives the child water to drink.</sub> | 媽媽水小孩。<br><sub>Nouns only ('mother water child')</sub> | 媽媽讓小孩喝水。<br><sub>Causative recovered ('has the child drink')</sub> |

</details>

<details>
<summary><strong>Auxiliary mT5-small ablations and representation geometry (Tables 5–6 &amp; Figures 3–4)</strong></summary>

#### Auxiliary mT5-small stack placement & ablation (Table 5)

| Configuration | Stack | BLEU ↑ | chrF++ ↑ |
| :-- | :-- | --: | --: |
| Standard fine-tuning | none | 2.79 | 3.81 |
| Middle-Layer Alignment | none | <ins>4.75</ins> | **5.94** |
| CLRR-Enc | encoder | 4.44 | 5.18 |
| LSR only | none | 4.54 | 5.01 |
| CLRR-Enc + LSR | encoder | 4.60 | 5.04 |
| CLRR-Dec + LSR | decoder | **4.83** | <ins>5.19</ins> |
| CLRR-Both + LSR | both | 3.45 | 4.58 |

#### Hyperparameter sensitivity (Figure 4)
Validation sweeps on mT5-small over skip distance $d \in \{1, 2, 3, 4\}$, rewiring strength $\alpha \in \{0.05, 0.10, 0.20\}$, and alignment weight $\lambda_{\text{align}} \in \{0.05, 0.10, 0.20\}$ confirm the default configuration ($d = 2, \alpha = 0.1, \lambda_{\text{align}} = 0.1$) across both BLEU and chrF++.

#### Token geometry (Figure 3) & sentence diversity (Table 6)
- **Within-sentence token cosine similarity (mT5-small, CLRR-Enc without LSR):** Rewiring lowers pairwise token similarity from Layer 3 onward, with the largest reduction at **Layer 4** (**0.793 → 0.654**, Δ = −0.139) and final Layer 8 dropping from **0.952 → 0.875**.
- **Sentence-level effective rank (NLLB-200 test set, $M = 575, D = 1{,}024$) [10]:**

| Configuration | Source EffRank | Target EffRank |
| :-- | --: | --: |
| Standard fine-tuning | 383.63 | 423.47 |
| CLRR-Enc + LSR | 387.67 | 411.58 |

For CLRR-Enc + LSR, the leading singular component accounts for **5.26%** of source variance and **4.68%** of target variance, confirming that sentence representations remain distributed across many dimensions without collapsing.

</details>

## Findings

The Amis–Mandarin experiments yield five key conclusions for parameter-neutral adaptation of multilingual translation models:

- **Consistent parameter-neutral gains across translation-pretrained backbones.** CLRR-Enc + LSR outperforms standard full fine-tuning and Middle-Layer Alignment on all three automatic metrics for both **mBART-50** and **NLLB-200** (+0.78 BLEU on each backbone; +5.03 chrF++ and +0.87 chrF++ (Zh) on mBART-50) with $P_{\text{add}} = 0$.
- **Residual rewiring benefits from bilingual alignment on mBART-50.** While LSR alone improves over standard fine-tuning (16.07 vs. 14.05 chrF++) and CLRR-Enc alone scores lower (13.24), combining both yields **19.08 chrF++** (+3.01 over LSR alone). Sentence-level bilingual supervision helps translate access to earlier token states into improved generation.
- **Full-parameter adaptation outperforms PEFT when full fine-tuning is feasible.** Full fine-tuning surpasses BitFit, Narrow LoRA, Strong LoRA A, and Strong LoRA B on both translation backbones; CLRR-Enc + LSR exceeds the strongest LoRA configurations by **6.35 BLEU** on mBART-50 and **2.82 BLEU** on NLLB-200, while adding only **2.2%** training time (32.5 vs. 31.8 min) and **< 0.4%** inference latency.
- **Prefix-linked improvements concentrate in *ma-* sentences and predicate recovery.** On mBART-50, the *ma-* subset gains **+8.81 chrF++** ($M = 246$), whereas *mi-*, *pa-*, and unmatched subsets shift by at most 0.47 points. Qualitative examples show recovery of verbal predicates and participant relations omitted under standard fine-tuning.
- **Token de-smoothing coexists with high-dimensional sentence geometry.** Detached encoder rewiring reduces within-sentence token similarity across middle and upper layers on mT5-small (Layer 4: 0.793 → 0.654), while joint training with LSR maintains high sentence-level effective rank on NLLB-200 (Source 387.67, Target 411.58).

## Reproducibility & Extension

### Bring your own parallel data

Create a directory `data_processed/<dataset_name>/` containing `train.csv`, `validation.csv`, and `test.csv` in UTF-8 with `source,target` headers:

```csv
source,target
"Minengneng koya wawa to cudad.","那個小孩在看書。"
"Mafuti' ko wawa i sasingalan.","小孩在窗邊睡著了。"
```

Pass `--data-dir data_processed/<dataset_name>` along with `--src-lang`, `--tgt-lang`, and `--bleu-tokenizer` (`zh` for Chinese or `13a` for Latin-script target languages) to `python -m amis_rewire.train`.

### Configure an experiment

| Setting | Flags (`amis_rewire.train`) | Purpose |
| :-- | :-- | :-- |
| Backbone & method | `--model`, `--model-name`, `--method` | Select backbone checkpoint and adaptation method |
| CLRR routing | `--rewire-stack`, `--rewire-distance`, `--rewire-strength` | Set target stack (`encoder`/`decoder`/`both`), skip $d$, and scale $\alpha$ |
| LSR objective | `--lsr-weight` (`--jepa-weight`) | Set alignment loss weight $\lambda_{\text{align}}$ |
| Optimization | `--learning-rate`, `--weight-decay`, `--warmup-ratio`, `--num-train-epochs`, `--seed` | Control AdamW schedule and reproducibility |
| Batching & precision | `--per-device-train-batch-size`, `--gradient-accumulation-steps`, `--bf16`, `--generation-precision` | Maintain effective batch size 128 and controlled decoding precision |
| Decoding & evaluation | `--eval-beams`, `--num-beams`, `--length-penalty`, `--bleu-tokenizer`, `--data-dir`, `--output-dir` | Configure beam search, tokenizer, splits, and artifact directory |

### Extend the codebase

| Add or change | Start here | Connect it to the pipeline |
| :-- | :-- | :-- |
| Residual routing rule | [`src/amis_rewire/clrr.py`](src/amis_rewire/clrr.py) | Expose through `wrap_model()` in [`src/amis_rewire/modeling.py`](src/amis_rewire/modeling.py) |
| Alignment objective | [`src/amis_rewire/lsr.py`](src/amis_rewire/lsr.py) | Wire through `wrap_model()` and CLI options in [`src/amis_rewire/train.py`](src/amis_rewire/train.py) |
| Backbone support | [`src/nllb_suite/modeling_nllb.py`](src/nllb_suite/modeling_nllb.py), [`src/amis_rewire/train.py`](src/amis_rewire/train.py) | Add checkpoint preset and language-code configuration |
| PEFT / alignment baseline | [`src/peft_baselines/train_peft.py`](src/peft_baselines/train_peft.py), [`src/comparative_baselines/middle_align_acl2025/train.py`](src/comparative_baselines/middle_align_acl2025/train.py) | Reuse shared data loader and `generation_metrics()` evaluator |
| Evaluation metric | [`src/amis_rewire/metrics.py`](src/amis_rewire/metrics.py) | Extend `generation_metrics()` and `paired_bootstrap_test()` |

### Verification tests

Run the unit and offline integration suite to verify dataset checksums, Table 7 prefix-subset counts, effective-rank calculations, CLRR/LSR parameter neutrality, PEFT adapters, and the end-to-end CLI pipeline:

```bash
python -m unittest discover -s tests -v
```

### Repository layout

```text
CLRR/
├── src/
│   ├── amis_rewire/            # CLRR, LSR, unified mBART-50/mT5 trainer, metrics & data prep
│   ├── nllb_suite/             # NLLB-200 training and multi-baseline evaluation suite
│   ├── peft_baselines/         # BitFit, Narrow LoRA, and Strong LoRA A/B adapters
│   └── comparative_baselines/  # Middle-Layer Alignment baseline (Liu & Niehues, 2025)
├── scripts/
│   ├── run_mbart_suite.sh      # Reproduce mBART-50 Table 1 & Table 2 runs
│   ├── run_nllb_suite.sh       # Reproduce NLLB-200 Table 1 runs
│   ├── run_mt5_suite.sh        # Reproduce auxiliary mT5-small Table 5 & Figure 4 sweeps
│   ├── unpack_parallel_data.py # Unpack Zheng et al. (2022) parallel.zip
│   ├── summarize_results.py    # Aggregate metrics.json into a summary table
│   └── analysis/               # Bootstrap CI, prefix subsets, token similarity, eff. rank, latency
├── data_processed/
│   └── amis_mandarin/          # Validated train (4,600), validation (576), and test (575) CSVs
├── notebooks/
│   └── colab_a100_run.ipynb    # Google Colab A100 reproduction notebook
└── tests/                      # Unit tests and offline end-to-end training smoke tests
```

## Limitations & Ethics

**Limitations.** Results characterize Amis → Mandarin dictionary-example translation on the selected pretrained backbones; transfer to other Amis varieties, genres, translation directions, and endangered languages remains to be tested. Paired bootstrap resampling captures test-set uncertainty from single-seed runs (mBART-50 chrF++ 95% CI includes zero, $p = 0.12$); multi-seed training would additionally quantify optimization variance. Surface-prefix subsets are heuristic and overlapping and do not substitute for linguist- or speaker-validated grammatical annotation. Finally, while inference overhead is minimal and $P_{\text{add}} = 0$, training requires full-backbone updates plus the target-encoding pass for LSR.

**Ethics.** This study uses the publicly accessible Amis–Mandarin parallel corpus of Zheng et al. (2022) [1], derived from the Central Amis online dictionary published by the Indigenous Languages Research and Development Foundation. Any educational, documentation, or revitalization deployment should be co-developed with Amis speakers and community stakeholders, adhere to the resource's terms of use, and pair automatic metrics with native-speaker evaluation of predicate meaning and grammatical distinctions.

## Citation

If you use this codebase or methodology in your research, please cite the accompanying manuscript and the Amis–Mandarin corpus [1]:

```bibtex
@inproceedings{anonymous-clrr-lsr-amis,
  title     = {Cross-Layer Residual Rewiring and Latent Semantic Regularization for Endangered-Language Translation: A Case Study on Amis--Mandarin},
  author    = {Anonymous},
  booktitle = {Anonymous ACL Submission},
  year      = {2026},
  note      = {Under review}
}

@inproceedings{zheng-etal-2022-parallel,
  title     = {A Parallel Corpus and Dictionary for {A}mis-{M}andarin Translation},
  author    = {Zheng, Francis and Marrese-Taylor, Edison and Matsuo, Yutaka},
  booktitle = {Proceedings of the 2nd International Workshop on Natural Language Processing for Digital Humanities},
  year      = {2022},
  address   = {Taipei, Taiwan},
  publisher = {Association for Computational Linguistics},
  pages     = {79--84},
  url       = {https://aclanthology.org/2022.nlp4dh-1.11/}
}
```

## References

[1] Francis Zheng, Edison Marrese-Taylor, and Yutaka Matsuo, “[A Parallel Corpus and Dictionary for Amis-Mandarin Translation](https://aclanthology.org/2022.nlp4dh-1.11/)”, in _Proceedings of the 2nd International Workshop on Natural Language Processing for Digital Humanities_, Taipei, Taiwan, pages 79–84, 2022.

[2] Yuqing Tang, Chau Tran, Xian Li, Peng-Jen Chen, Naman Goyal, Vishrav Chaudhary, Jiatao Gu, and Angela Fan, “[Multilingual Translation with Extensible Multilingual Pretraining and Finetuning](https://arxiv.org/abs/2008.00401)”, 2020.

[3] Marta R. Costa-Jussà et al., “[No Language Left Behind: Scaling Human-Centered Machine Translation](https://arxiv.org/abs/2207.04672)”, 2022.

[4] Linting Xue, Noah Constant, Adam Roberts, Mihir Kale, Rami Al-Rfou, Aditya Siddhant, Aditya Barua, and Colin Raffel, “[mT5: A Massively Multilingual Pre-trained Text-to-Text Transformer](https://aclanthology.org/2021.naacl-main.41/)”, in _Proceedings of NAACL-HLT 2021_, pages 483–498, 2021.

[5] Danni Liu and Jan Niehues, “[Middle-Layer Representation Alignment for Cross-Lingual Transfer in Fine-Tuned LLMs](https://aclanthology.org/2025.acl-long.778/)”, in _Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_, Vienna, Austria, pages 15979–15996, 2025.

[6] Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen, “[LoRA: Low-Rank Adaptation of Large Language Models](https://openreview.net/forum?id=nZeVKeeFYf9)”, in _International Conference on Learning Representations (ICLR)_, 2022.

[7] Elad Ben Zaken, Yoav Goldberg, and Shauli Ravfogel, “[BitFit: Simple Parameter-efficient Fine-tuning for Transformer-based Masked Language-models](https://aclanthology.org/2022.acl-short.1/)”, in _Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers)_, Dublin, Ireland, pages 1–9, 2022.

[8] Han Shi, Jiahui Gao, Hang Xu, Xiaodan Liang, Zhenguo Li, Lingpeng Kong, Stephen M. S. Lee, and James Kwok, “[Revisiting Over-smoothing in BERT from the Perspective of Graph](https://openreview.net/forum?id=dUV91uaXm3)”, in _International Conference on Learning Representations (ICLR)_, 2022.

[9] Kawin Ethayarajh, “[How Contextual are Contextualized Word Representations? Comparing the Geometry of BERT, ELMo, and GPT-2 Embeddings](https://aclanthology.org/D19-1006/)”, in _Proceedings of EMNLP-IJCNLP 2019_, Hong Kong, China, pages 55–65, 2019.

[10] Olivier Roy and Martin Vetterli, “[The effective rank: A measure of effective dimensionality](https://ieeexplore.ieee.org/document/7098875)”, in _15th European Signal Processing Conference (EUSIPCO)_, pages 606–610, 2007.

[11] Matt Post, “[A Call for Clarity in Reporting BLEU Scores](https://aclanthology.org/W18-6319/)”, in _Proceedings of the Third Conference on Machine Translation (WMT)_, Brussels, Belgium, pages 186–191, 2018.

[12] Kishore Papineni, Salim Roukos, Todd Ward, and Wei-Jing Zhu, “[Bleu: a Method for Automatic Evaluation of Machine Translation](https://aclanthology.org/P02-1040/)”, in _Proceedings of the 40th Annual Meeting of the Association for Computational Linguistics_, Philadelphia, Pennsylvania, USA, pages 311–318, 2002.

[13] Maja Popović, “[chrF++: words helping character n-grams](https://aclanthology.org/W17-4770/)”, in _Proceedings of the Second Conference on Machine Translation (WMT)_, Copenhagen, Denmark, pages 612–618, 2017.

[14] Philipp Koehn, “[Statistical Significance Tests for Machine Translation Evaluation](https://aclanthology.org/W04-3250/)”, in _Proceedings of EMNLP 2004_, Barcelona, Spain, pages 388–395, 2004.
