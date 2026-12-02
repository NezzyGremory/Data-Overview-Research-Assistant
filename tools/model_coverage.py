"""Run every registered model once on a small public dataset and report status.

Usage: python tools/model_coverage.py [--out docs/model_coverage.md]

Each model is trained through MLEvaluator exactly as the app does. A model is
EVALUATED, FAILED (with the error text), or UNAVAILABLE (optional dependency
missing). Nothing is filled in for models that do not run.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ml.evaluation import MLEvaluator  # noqa: E402
from app.ml.registry import MODEL_REGISTRY, ModelRegistry  # noqa: E402

SLOW_PREFIXES = ("pytorch_", "tensorflow_")


def datasets():
    from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, load_wine

    def frame(loader, target_name):
        bunch = loader(as_frame=True)
        data = bunch.frame.copy()
        data = data.rename(columns={bunch.frame.columns[-1]: target_name})
        return data

    return {
        "binary_classification": (frame(load_breast_cancer, "target"), "target"),
        "multiclass_classification": (frame(load_wine, "target"), "target"),
        "regression": (frame(load_diabetes, "target"), "target"),
        "clustering": (frame(load_iris, "target").drop(columns="target"), None),
        "anomaly_detection": (frame(load_wine, "target").drop(columns="target"), None),
    }


def run(include_slow: bool):
    data = datasets()
    rows = []
    for task, (frame, target) in data.items():
        for spec in ModelRegistry.get_models_for_task(task, available_only=False):
            method_id = next(k for k, v in MODEL_REGISTRY.items() if v is spec)
            available, reason = ModelRegistry.is_available(spec)
            if not available:
                rows.append((task, method_id, "UNAVAILABLE", str(reason), 0.0, ""))
                continue
            if method_id.startswith(SLOW_PREFIXES) and not include_slow:
                rows.append((task, method_id, "SKIPPED", "model deep learning dilewati (--include-slow)", 0.0, ""))
                continue
            started = time.time()
            kwargs = {"dataframe": frame, "task": task, "methods": [method_id]}
            if target:
                kwargs["target"] = target
            try:
                result = MLEvaluator(cv=3).evaluate(**kwargs)
            except Exception as exc:  # the evaluator should not raise
                rows.append((task, method_id, "FAILED", f"exception: {exc}", time.time() - started, ""))
                continue
            elapsed = time.time() - started
            if result.get("results"):
                top = result["results"][0]
                key = result.get("ranking_metric") or next(iter(top["metrics"]), "")
                value = top["metrics"].get(key, top["metrics"].get("silhouette", ""))
                rows.append((task, method_id, "EVALUATED", "", elapsed, f"{key}={value}"))
            else:
                failed = result.get("failed_methods") or [{}]
                rows.append((task, method_id, "FAILED", str(failed[0].get("error") or result.get("message")), elapsed, ""))
    return rows


def to_markdown(rows) -> str:
    frame = pd.DataFrame(rows, columns=["task", "model", "status", "note", "seconds", "score"])
    counts = frame.groupby(["task", "status"]).size().unstack(fill_value=0)
    statuses = list(counts.columns)
    summary = ["| Task | " + " | ".join(statuses) + " |", "|---|" + "---:|" * len(statuses)]
    for task, row in counts.iterrows():
        summary.append(f"| {task} | " + " | ".join(str(int(row[s])) for s in statuses) + " |")
    lines = [
        "# Cakupan model terdaftar",
        "",
        "Dihasilkan oleh `tools/model_coverage.py`. Dataset: breast_cancer, wine, diabetes, iris (bawaan scikit-learn).",
        "Skor hanya bukti bahwa model berjalan di dataset kecil ini, bukan klaim akurasi umum.",
        "",
        "## Ringkasan",
        "",
        "\n".join(summary),
        "",
        "## Rincian",
        "",
        "| Task | Model | Status | Skor | Detik | Catatan |",
        "|---|---|---|---|---:|---|",
    ]
    for r in rows:
        note = str(r[3]).replace("|", "/").replace("\n", " ")[:140]
        lines.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[5]} | {r[4]:.1f} | {note} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="")
    parser.add_argument("--include-slow", action="store_true")
    args = parser.parse_args()
    results = run(args.include_slow)
    text = to_markdown(results)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
