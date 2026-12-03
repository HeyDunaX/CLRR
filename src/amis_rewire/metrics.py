"""Corpus-level translation metrics and paired bootstrap significance testing.

Implements Section 4.3, Appendix B, and Appendix C.1 of the paper:
- BLEU with SacreBLEU's Chinese character tokenizer (``tokenize="zh"``)
- chrF++ (character n-grams 1-6 + word unigrams/bigrams, beta=2)
- chrF++ (Zh): chrF++ computed after tokenizing with SacreBLEU's ``TokenizerZh``
- Non-parametric paired bootstrap resampling (Koehn, 2004; 10,000 iterations)
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import sacrebleu
from sacrebleu.metrics import BLEU, CHRF
from sacrebleu.tokenizers.tokenizer_zh import TokenizerZh


BLEU_METRIC_ZH = BLEU(tokenize="zh")
BLEU_METRIC_13A = BLEU(tokenize="13a")
CHRFPP_METRIC = CHRF(word_order=2)
TOKENIZER_ZH = TokenizerZh()


def _chrfpp_zh_score(predictions: list[str], references: list[str]) -> float:
    """Compute chrF++ after separating Chinese characters with TokenizerZh (Appendix B.3)."""
    preds_zh = [TOKENIZER_ZH(prediction) for prediction in predictions]
    refs_zh = [[TOKENIZER_ZH(reference) for reference in references]]
    return float(CHRFPP_METRIC.corpus_score(preds_zh, refs_zh).score)


def generation_metrics(
    predictions: list[str],
    references: list[str],
    tokenize: str = "zh",
    *,
    include_chrf_zh: bool = True,
) -> dict[str, float]:
    """Compute corpus-level BLEU, chrF++, and (for zh) chrF++ (Zh)."""
    if not predictions or len(predictions) != len(references):
        raise ValueError("Predictions and original references must have the same nonzero length")
    clean_preds = [prediction.strip() for prediction in predictions]
    clean_refs = [reference.strip() for reference in references]
    bleu_metric = (
        BLEU_METRIC_ZH
        if tokenize == "zh"
        else (BLEU_METRIC_13A if tokenize == "13a" else BLEU(tokenize=tokenize))
    )
    scores: dict[str, float] = {
        "bleu": float(bleu_metric.corpus_score(clean_preds, [clean_refs]).score),
        "chrf++": float(CHRFPP_METRIC.corpus_score(clean_preds, [clean_refs]).score),
    }
    if include_chrf_zh and tokenize == "zh":
        scores["chrf++_zh"] = _chrfpp_zh_score(clean_preds, clean_refs)
    return scores


def safe_decode_inputs(predictions: np.ndarray, pad_token_id: int = 0) -> np.ndarray:
    """Replace -100 ignore tokens with ``pad_token_id`` prior to tokenizer decoding."""
    predictions = np.asarray(predictions)
    return np.where(predictions != -100, predictions, pad_token_id)


def build_compute_metrics(
    tokenizer: Any,
    references: list[str],
    tokenize: str = "zh",
    *,
    include_chrf_zh: bool = True,
):
    """Bind raw CSV references to produce a Hugging Face Trainer compute_metrics callback."""
    raw_references = tuple(references)

    def compute_metrics(eval_prediction: Any) -> dict[str, float]:
        predictions, _labels = eval_prediction
        if isinstance(predictions, tuple):
            predictions = predictions[0]
        pad_id = getattr(tokenizer, "pad_token_id", 0)
        decoded = tokenizer.batch_decode(
            safe_decode_inputs(predictions, 0 if pad_id is None else pad_id),
            skip_special_tokens=True,
        )
        return generation_metrics(
            decoded,
            list(raw_references),
            tokenize=tokenize,
            include_chrf_zh=include_chrf_zh,
        )

    return compute_metrics


def metric_protocol(tokenize: str = "zh") -> dict[str, Any]:
    """Return a machine-readable specification of the SacreBLEU scoring protocol."""
    return {
        "reference": "original_csv",
        "library": "sacrebleu",
        "version": sacrebleu.__version__,
        "aggregation": "corpus",
        "bleu_tokenizer": tokenize,
        "bleu_lowercase": False,
        "bleu_smooth_method": "exp",
        "bleu_effective_order": False,
        "chrf_char_order": 6,
        "chrf_word_order": 2,
        "chrf_beta": 2,
        "chrf_lowercase": False,
        "chrf_whitespace": False,
        "chrf_eps_smoothing": False,
        "chrf_zh_tokenizer": "TokenizerZh" if tokenize == "zh" else None,
    }


def load_prediction_csv(
    prediction_path: str | Path,
    reference_path: str | Path | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Load ordered (sources, references, predictions) and verify alignment if reference_path is given."""
    with Path(prediction_path).open(encoding="utf-8-sig", newline="") as handle:
        pred_rows = list(csv.DictReader(handle))
    if not pred_rows:
        raise ValueError(f"Empty prediction CSV: {prediction_path}")

    if reference_path is not None:
        with Path(reference_path).open(encoding="utf-8-sig", newline="") as handle:
            ref_rows = list(csv.DictReader(handle))
        if len(pred_rows) != len(ref_rows):
            raise ValueError(
                f"Prediction/reference row count mismatch: {len(pred_rows)} vs {len(ref_rows)}"
            )
        for index, (pred, ref) in enumerate(zip(pred_rows, ref_rows)):
            if "source" in pred and pred["source"].strip() != ref["source"].strip():
                raise ValueError(f"Prediction source order mismatch at row {index}")
            if "index" in pred and int(pred["index"]) != index:
                raise ValueError(f"Prediction index mismatch at row {index}")
            if "target" in pred and pred["target"].strip() != ref["target"].strip():
                raise ValueError(f"Prediction target mismatch at row {index}")
        sources = [row["source"].strip() for row in ref_rows]
        references = [row["target"].strip() for row in ref_rows]
    else:
        if "target" not in pred_rows[0]:
            raise ValueError("Either reference_path or a 'target' column in prediction_path is required")
        sources = [row.get("source", "").strip() for row in pred_rows]
        references = [row["target"].strip() for row in pred_rows]

    predictions = [row["prediction"].strip() for row in pred_rows]
    return sources, references, predictions


def score_prediction_csv(
    prediction_path: str | Path,
    reference_path: str | Path | None = None,
    tokenize: str = "zh",
) -> dict[str, float]:
    """Score a saved prediction CSV against original references."""
    _sources, references, predictions = load_prediction_csv(prediction_path, reference_path)
    return generation_metrics(predictions, references, tokenize=tokenize)


def paired_bootstrap_test(
    baseline_preds: list[str],
    candidate_preds: list[str],
    references: list[str],
    *,
    metric_name: str = "chrf++",
    n_iterations: int = 10000,
    seed: int = 42,
    tokenize: str = "zh",
) -> dict[str, float]:
    """Run non-parametric paired bootstrap resampling (Koehn, 2004; Appendix C.1).

    Resamples sentence indices with replacement for ``n_iterations`` draws,
    recomputes corpus-level scores on each resample, and reports the observed
    difference, percentile 95% confidence interval, and two-sided p-value.
    """
    n = len(references)
    if n == 0 or len(baseline_preds) != n or len(candidate_preds) != n:
        raise ValueError("baseline_preds, candidate_preds, and references must share the same nonzero length")

    clean_base = [p.strip() for p in baseline_preds]
    clean_cand = [p.strip() for p in candidate_preds]
    clean_refs = [r.strip() for r in references]

    if metric_name == "bleu":
        metric_obj = BLEU(tokenize=tokenize)
        base_inputs, cand_inputs, ref_inputs = clean_base, clean_cand, clean_refs
    elif metric_name == "chrf++":
        metric_obj = CHRF(word_order=2)
        base_inputs, cand_inputs, ref_inputs = clean_base, clean_cand, clean_refs
    elif metric_name == "chrf++_zh":
        metric_obj = CHRF(word_order=2)
        base_inputs = [TOKENIZER_ZH(p) for p in clean_base]
        cand_inputs = [TOKENIZER_ZH(p) for p in clean_cand]
        ref_inputs = [TOKENIZER_ZH(r) for r in clean_refs]
    else:
        raise ValueError(f"Unsupported metric_name '{metric_name}'; choose from bleu, chrf++, chrf++_zh")

    # Precompute sentence-level sufficient statistics once for fast, exact corpus resampling.
    base_stats = [metric_obj._extract_corpus_statistics([h], [[r]]) for h, r in zip(base_inputs, ref_inputs)]
    cand_stats = [metric_obj._extract_corpus_statistics([h], [[r]]) for h, r in zip(cand_inputs, ref_inputs)]
    base_arr = np.asarray(base_stats, dtype=np.float64)
    cand_arr = np.asarray(cand_stats, dtype=np.float64)

    obs_base = float(metric_obj._compute_score_from_stats(base_arr.sum(axis=0).tolist()).score)
    obs_cand = float(metric_obj._compute_score_from_stats(cand_arr.sum(axis=0).tolist()).score)
    obs_delta = obs_cand - obs_base

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_iterations, dtype=np.float64)
    for i in range(n_iterations):
        indices = rng.integers(0, n, size=n)
        s_base = metric_obj._compute_score_from_stats(base_arr[indices].sum(axis=0).tolist()).score
        s_cand = metric_obj._compute_score_from_stats(cand_arr[indices].sum(axis=0).tolist()).score
        deltas[i] = s_cand - s_base

    ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])
    # Two-sided bootstrap p-value centered under H0 (delta = 0)
    centered = deltas - np.mean(deltas)
    p_two_sided = float((np.sum(np.abs(centered) >= abs(obs_delta)) + 1) / (n_iterations + 1))

    return {
        "metric": metric_name,
        "n_sentences": n,
        "n_iterations": n_iterations,
        "baseline_score": obs_base,
        "candidate_score": obs_cand,
        "delta": obs_delta,
        "ci_95_low": float(ci_low),
        "ci_95_high": float(ci_high),
        "p_value": p_two_sided,
    }
