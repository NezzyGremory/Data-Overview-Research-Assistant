"""Deterministic dataset summaries for Tanya DORA tools (no language model).

The functions here read a pandas DataFrame and return small, JSON-safe
dictionaries. Large tables are summarised from a fixed random sample so a
tool call stays fast; the result says when that happened.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd

MAX_SAMPLE_ROWS = 50_000
MAX_NUMERIC_COLUMNS = 25
MAX_CATEGORICAL_COLUMNS = 20
MAX_LISTED_COLUMNS = 15
_VALUE_CHARS = 40

# Ordered by how strongly the name implies a prediction target.
_TARGET_HINTS = (
    "target", "label", "labels", "class", "kelas", "y", "outcome", "churn", "fraud",
    "default", "diagnosis", "survived", "status", "hasil", "price", "harga", "sales",
    "penjualan", "rating", "score", "skor", "category", "kategori",
)
_ID_HINTS = re.compile(r"(?:^id$|[_\s-]id$|^id[_\s-]|uuid|guid|^kode|^code|^nik$|^nim$|^no[_\s.]|index$)")
# camelCase / PascalCase identifiers such as "PassengerId" or "customerID".
_CAMEL_ID = re.compile(r"[a-z](?:Id|ID)$")
_DATE_HINTS = re.compile(r"(?:date|tanggal|tgl|time|waktu|timestamp|periode|bulan|month|year|tahun)")


def summarize_dataframe(
    dataframe: pd.DataFrame,
    name: str | None = None,
    *,
    max_rows: int = MAX_SAMPLE_ROWS,
) -> dict[str, Any]:
    """Return an overview of shape, quality, column profiles and next steps."""
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("A pandas DataFrame is required.")
    total_rows, total_columns = (int(value) for value in dataframe.shape)
    frame, sampled = _sample(dataframe, max_rows)
    rows = int(frame.shape[0])

    kinds = {str(column): _column_kind(frame[column], rows) for column in frame.columns}
    type_counts: dict[str, int] = {}
    for kind in kinds.values():
        type_counts[kind] = type_counts.get(kind, 0) + 1

    missing_counts = frame.isna().sum()
    total_cells = max(1, rows * max(1, total_columns))
    missing_columns = sorted(
        (
            {"column": str(column), "missing_pct": _pct(count, rows)}
            for column, count in missing_counts.items()
            if count > 0
        ),
        key=lambda item: -item["missing_pct"],
    )

    duplicate_rows = _duplicate_count(frame)
    numeric_profiles = []
    categorical_profiles = []
    datetime_profiles = []
    text_profiles = []
    identifiers = []
    constants = []
    for column in frame.columns:
        series = frame[column]
        label = str(column)
        kind = kinds[label]
        non_null = series.dropna()
        unique = int(non_null.nunique()) if len(non_null) else 0
        if len(non_null) and unique <= 1:
            constants.append(label)
        if kind == "identifier":
            identifiers.append(label)
        elif kind == "numeric" and len(numeric_profiles) < MAX_NUMERIC_COLUMNS:
            numeric_profiles.append(_numeric_profile(label, non_null))
        elif kind in {"categorical", "boolean"} and len(categorical_profiles) < MAX_CATEGORICAL_COLUMNS:
            categorical_profiles.append(_categorical_profile(label, non_null, rows, top=3))
        elif kind == "datetime":
            profile = _datetime_profile(label, non_null)
            if profile:
                datetime_profiles.append(profile)
        elif kind == "text" and len(text_profiles) < MAX_LISTED_COLUMNS:
            lengths = non_null.astype(str).str.len()
            text_profiles.append(
                {"column": label, "avg_length": _round(lengths.mean()), "unique": unique}
            )

    correlations = _strong_correlations(frame, kinds)
    targets = _target_candidates(frame, kinds, rows)
    summary: dict[str, Any] = {
        "dataset": str(name or "Dataset"),
        "rows": total_rows,
        "columns": total_columns,
        "summarized_rows": rows,
        "sampled": sampled,
        "memory_mb": _round(dataframe.memory_usage(deep=False).sum() / 1_048_576),
        "column_type_counts": type_counts,
        "missing": {
            "missing_cells_pct": _pct(int(missing_counts.sum()), total_cells),
            "columns_with_missing": len(missing_columns),
            "top_columns": missing_columns[:MAX_LISTED_COLUMNS],
        },
        "duplicates": {"duplicate_rows": duplicate_rows, "duplicate_pct": _pct(duplicate_rows, rows)},
        "numeric_columns": numeric_profiles,
        "categorical_columns": categorical_profiles,
        "datetime_columns": datetime_profiles,
        "text_columns": text_profiles,
        "identifier_columns": identifiers[:MAX_LISTED_COLUMNS],
        "constant_columns": constants[:MAX_LISTED_COLUMNS],
        "strong_correlations": correlations,
        "target_candidates": targets,
    }
    if total_columns > len(numeric_profiles) + len(categorical_profiles) + len(datetime_profiles) + len(text_profiles) + len(identifiers):
        summary["omitted_column_profiles"] = True
    summary["observations"] = _observations(summary)
    summary["suggested_next_steps"] = _next_steps(summary)
    return summary


def describe_column(
    dataframe: pd.DataFrame,
    column: str,
    *,
    max_rows: int = MAX_SAMPLE_ROWS,
) -> dict[str, Any]:
    """Detailed, bounded profile of one column."""
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("A pandas DataFrame is required.")
    matches = [item for item in dataframe.columns if str(item) == str(column)]
    if not matches:
        folded = str(column).casefold().strip()
        matches = [item for item in dataframe.columns if str(item).casefold().strip() == folded]
    if not matches:
        available = [str(item) for item in list(dataframe.columns)[:40]]
        return {"available": False, "detail": f"Kolom '{column}' tidak ditemukan.", "columns": available}
    frame, sampled = _sample(dataframe[[matches[0]]], max_rows)
    series = frame[matches[0]]
    rows = int(len(series))
    non_null = series.dropna()
    kind = _column_kind(series, rows)
    result: dict[str, Any] = {
        "available": True,
        "column": str(matches[0]),
        "dtype": str(series.dtype),
        "kind": kind,
        "summarized_rows": rows,
        "sampled": sampled,
        "missing": int(series.isna().sum()),
        "missing_pct": _pct(int(series.isna().sum()), rows),
        "unique": int(non_null.nunique()),
        "examples": [_value(item) for item in non_null.drop_duplicates().head(5).tolist()],
    }
    if kind == "numeric":
        numeric = pd.to_numeric(non_null, errors="coerce").dropna()
        result.update(_numeric_profile(str(matches[0]), numeric))
        result["quantiles"] = {
            label: _round(numeric.quantile(q)) for label, q in (("p5", 0.05), ("q1", 0.25), ("q3", 0.75), ("p95", 0.95))
        } if len(numeric) else {}
        if len(numeric) and numeric.nunique() > 1:
            counts, edges = np.histogram(numeric.to_numpy(dtype=float), bins=10)
            result["histogram"] = [
                {"from": _round(edges[i]), "to": _round(edges[i + 1]), "count": int(counts[i])}
                for i in range(len(counts))
            ]
    elif kind in {"categorical", "boolean", "identifier"}:
        result.update(_categorical_profile(str(matches[0]), non_null, rows, top=10))
    elif kind == "datetime":
        result.update(_datetime_profile(str(matches[0]), non_null) or {})
    else:
        lengths = non_null.astype(str).str.len()
        result["length"] = {
            "min": int(lengths.min()) if len(lengths) else 0,
            "avg": _round(lengths.mean()) if len(lengths) else 0,
            "max": int(lengths.max()) if len(lengths) else 0,
        }
        result.update(_categorical_profile(str(matches[0]), non_null, rows, top=5))
    return result


def format_summary_text(summary: dict[str, Any]) -> str:
    """Plain-text Indonesian rendering, used when no local model is available."""
    lines = [f"Ringkasan dataset {summary.get('dataset', 'aktif')}"]
    type_counts = summary.get("column_type_counts") or {}
    type_labels = {
        "numeric": "numerik", "categorical": "kategorikal", "datetime": "tanggal/waktu",
        "text": "teks", "boolean": "boolean", "identifier": "ID",
    }
    composition = ", ".join(
        f"{count} {type_labels.get(kind, kind)}" for kind, count in sorted(type_counts.items(), key=lambda item: -item[1])
    )
    lines.append("")
    lines.append("Gambaran umum")
    lines.append(f"• {_fmt(summary.get('rows', 0))} baris × {_fmt(summary.get('columns', 0))} kolom ({composition}).")
    if summary.get("sampled"):
        lines.append(f"• Angka dihitung dari sampel {_fmt(summary.get('summarized_rows', 0))} baris.")

    lines.append("")
    lines.append("Kualitas data")
    missing = summary.get("missing") or {}
    if missing.get("columns_with_missing"):
        top = ", ".join(
            f"{item['column']} ({_fmt(item['missing_pct'])}%)" for item in missing.get("top_columns", [])[:4]
        )
        lines.append(
            f"• {missing['columns_with_missing']} kolom punya nilai kosong "
            f"({_fmt(missing.get('missing_cells_pct', 0))}% sel). Terbanyak: {top}."
        )
    else:
        lines.append("• Tidak ada nilai kosong.")
    duplicates = summary.get("duplicates") or {}
    if duplicates.get("duplicate_rows"):
        lines.append(f"• {duplicates['duplicate_rows']} baris duplikat ({_fmt(duplicates.get('duplicate_pct', 0))}%).")
    else:
        lines.append("• Tidak ada baris duplikat persis.")
    if summary.get("constant_columns"):
        lines.append(f"• Kolom bernilai tunggal: {', '.join(summary['constant_columns'][:5])}.")
    if summary.get("identifier_columns"):
        lines.append(f"• Kolom mirip ID (bukan fitur): {', '.join(summary['identifier_columns'][:5])}.")

    numeric = summary.get("numeric_columns") or []
    categorical = summary.get("categorical_columns") or []
    if numeric or categorical:
        lines.append("")
        lines.append("Kolom penting")
        constants = set(summary.get("constant_columns") or [])
        for item in [entry for entry in numeric if entry["column"] not in constants][:5]:
            lines.append(
                f"• {item['column']}: {_fmt(item.get('min'))} – {_fmt(item.get('max'))}, "
                f"median {_fmt(item.get('median'))}"
                + (f", {item['outliers_iqr']} outlier (IQR)" if item.get("outliers_iqr") else "")
                + "."
            )
        for item in [entry for entry in categorical if entry["column"] not in constants][:4]:
            top_values = item.get("top_values") or []
            if top_values:
                first = top_values[0]
                lines.append(
                    f"• {item['column']}: {item.get('unique', 0)} kategori, terbanyak "
                    f"'{first['value']}' ({_fmt(first['pct'])}%)."
                )
        for item in (summary.get("datetime_columns") or [])[:2]:
            lines.append(f"• {item['column']}: {item.get('start')} s.d. {item.get('end')}.")

    observations = summary.get("observations") or []
    if observations:
        lines.append("")
        lines.append("Temuan")
        lines.extend(f"• {item}" for item in observations[:5])
    steps = summary.get("suggested_next_steps") or []
    if steps:
        lines.append("")
        lines.append("Saran langkah berikutnya")
        lines.extend(f"{index}. {item}" for index, item in enumerate(steps[:5], start=1))
    return "\n".join(lines)


# ── helpers ─────────────────────────────────────────────────────────────────


def _sample(dataframe: pd.DataFrame, max_rows: int) -> tuple[pd.DataFrame, bool]:
    limit = max(1, int(max_rows))
    if len(dataframe) > limit:
        return dataframe.sample(n=limit, random_state=0), True
    return dataframe, False


def _looks_like_identifier_name(raw_name: str) -> bool:
    return bool(_ID_HINTS.search(raw_name.casefold()) or _CAMEL_ID.search(raw_name))


def _column_kind(series: pd.Series, rows: int) -> str:
    raw_name = str(series.name)
    name = raw_name.casefold()
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    non_null = series.dropna()
    unique = int(non_null.nunique()) if len(non_null) else 0
    unique_ratio = unique / max(1, len(non_null))
    if pd.api.types.is_numeric_dtype(series):
        if pd.api.types.is_integer_dtype(series) and unique_ratio > 0.95:
            if _looks_like_identifier_name(raw_name):
                return "identifier"
            # A run of consecutive integers (1, 2, 3, ...) is a row number, not a measurement.
            if len(non_null) > 20 and unique == len(non_null):
                ordered = np.sort(non_null.to_numpy())
                if np.all(np.diff(ordered) == 1):
                    return "identifier"
        if unique == 2:
            return "boolean"
        return "numeric"
    if len(non_null) == 0:
        return "categorical"
    if _DATE_HINTS.search(name):
        probe = non_null.astype(str).head(200)
        parsed = pd.to_datetime(probe, errors="coerce", format="mixed")
        if parsed.notna().mean() >= 0.9:
            return "datetime"
    if unique_ratio > 0.95 and len(non_null) > 20:
        lengths = non_null.astype(str).str.len()
        if lengths.mean() > 40:
            return "text"
        return "identifier"
    if unique <= max(50, int(0.05 * max(rows, 1))):
        return "categorical"
    lengths = non_null.astype(str).str.len()
    return "text" if lengths.mean() > 30 else "categorical"


def _numeric_profile(label: str, values: pd.Series) -> dict[str, Any]:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if numeric.empty:
        return {"column": label}
    q1, q3 = numeric.quantile(0.25), numeric.quantile(0.75)
    iqr = q3 - q1
    outliers = int(((numeric < q1 - 1.5 * iqr) | (numeric > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0
    skew = numeric.skew() if len(numeric) > 2 else 0.0
    return {
        "column": label,
        "min": _round(numeric.min()),
        "max": _round(numeric.max()),
        "mean": _round(numeric.mean()),
        "median": _round(numeric.median()),
        "std": _round(numeric.std()) if len(numeric) > 1 else 0.0,
        "skew": _round(skew),
        "outliers_iqr": outliers,
        "outlier_pct": _pct(outliers, len(numeric)),
        "zeros_pct": _pct(int((numeric == 0).sum()), len(numeric)),
    }


def _categorical_profile(label: str, values: pd.Series, rows: int, *, top: int) -> dict[str, Any]:
    counts = values.astype(str).value_counts().head(top)
    return {
        "column": label,
        "unique": int(values.nunique()),
        "top_values": [
            {"value": _value(value), "count": int(count), "pct": _pct(int(count), rows)}
            for value, count in counts.items()
        ],
    }


def _datetime_profile(label: str, values: pd.Series) -> dict[str, Any] | None:
    if pd.api.types.is_datetime64_any_dtype(values):
        parsed = values
    else:
        parsed = pd.to_datetime(values.astype(str), errors="coerce", format="mixed")
    parsed = parsed.dropna()
    if parsed.empty:
        return None
    start, end = parsed.min(), parsed.max()
    return {
        "column": label,
        "start": str(start.date() if hasattr(start, "date") else start),
        "end": str(end.date() if hasattr(end, "date") else end),
        "span_days": int((end - start).days) if hasattr(end - start, "days") else None,
    }


def _duplicate_count(frame: pd.DataFrame) -> int:
    try:
        return int(frame.duplicated().sum())
    except TypeError:
        # Unhashable cells (lists/dicts): compare their string form instead.
        return int(frame.astype(str).duplicated().sum())


def _strong_correlations(frame: pd.DataFrame, kinds: dict[str, str]) -> list[dict[str, Any]]:
    numeric_columns = [column for column in frame.columns if kinds[str(column)] == "numeric"][:30]
    if len(numeric_columns) < 2:
        return []
    matrix = frame[numeric_columns].apply(pd.to_numeric, errors="coerce").corr(method="pearson")
    pairs = []
    for i, left in enumerate(numeric_columns):
        for right in numeric_columns[i + 1 :]:
            value = matrix.loc[left, right]
            if pd.notna(value) and abs(value) >= 0.7:
                pairs.append({"columns": [str(left), str(right)], "pearson_r": _round(value)})
    pairs.sort(key=lambda item: -abs(item["pearson_r"]))
    return pairs[:5]


def _target_candidates(frame: pd.DataFrame, kinds: dict[str, str], rows: int) -> list[dict[str, Any]]:
    candidates = []
    for column in frame.columns:
        label = str(column)
        kind = kinds[label]
        if kind in {"identifier", "text", "datetime"}:
            continue
        unique = int(frame[column].nunique(dropna=True))
        if unique <= 1:
            continue
        task = "klasifikasi" if kind in {"boolean", "categorical"} or unique <= 10 else "regresi"
        normalized = label.casefold().strip()
        if normalized in _TARGET_HINTS:
            candidates.append(
                {
                    "column": label,
                    "suggested_task": task,
                    "reason": "nama kolom",
                    "_priority": _TARGET_HINTS.index(normalized),
                }
            )
    candidates.sort(key=lambda item: item["_priority"])
    for item in candidates:
        item.pop("_priority", None)
    if not candidates and len(frame.columns) > 1:
        last = frame.columns[-1]
        kind = kinds[str(last)]
        unique = int(frame[last].nunique(dropna=True))
        if kind in {"boolean", "categorical"} and 2 <= unique <= 20:
            candidates.append({"column": str(last), "suggested_task": "klasifikasi", "reason": "kolom terakhir berkategori sedikit"})
    return candidates[:3]


def _observations(summary: dict[str, Any]) -> list[str]:
    notes = []
    for item in summary["missing"]["top_columns"]:
        if item["missing_pct"] >= 30:
            notes.append(f"Kolom {item['column']} kosong {_fmt(item['missing_pct'])}%; pertimbangkan alasan kehilangannya sebelum imputasi atau dibuang.")
    for item in summary["numeric_columns"]:
        if item.get("outlier_pct", 0) >= 5:
            notes.append(f"Kolom {item['column']} punya {_fmt(item['outlier_pct'])}% nilai di luar batas IQR; periksa apakah salah catat atau kasus nyata.")
        elif abs(item.get("skew") or 0) >= 2:
            notes.append(f"Distribusi {item['column']} sangat miring (skew {_fmt(item['skew'])}); median lebih mewakili daripada mean.")
    for pair in summary["strong_correlations"][:3]:
        left, right = pair["columns"]
        notes.append(f"{left} dan {right} berkorelasi kuat (r = {pair['pearson_r']:.2f}); bisa redundan sebagai fitur. Korelasi bukan sebab-akibat.")
    for item in summary["categorical_columns"]:
        top_values = item.get("top_values") or []
        if top_values and top_values[0]["pct"] >= 90 and item.get("unique", 0) > 1:
            notes.append(f"Kolom {item['column']} didominasi '{top_values[0]['value']}' ({_fmt(top_values[0]['pct'])}%); kelas sangat tidak seimbang.")
    return notes[:8]


def _next_steps(summary: dict[str, Any]) -> list[str]:
    steps = []
    if summary["missing"]["columns_with_missing"]:
        steps.append("Tangani nilai kosong per kolom sesuai penyebabnya (hapus, imputasi, atau biarkan dengan penanda).")
    if summary["duplicates"]["duplicate_rows"]:
        steps.append("Periksa baris duplikat lalu hapus yang memang terkonfirmasi ganda.")
    if summary["identifier_columns"] or summary["constant_columns"]:
        steps.append("Keluarkan kolom ID dan kolom bernilai tunggal dari fitur model.")
    if any(item.get("outliers_iqr") for item in summary["numeric_columns"]):
        steps.append("Tinjau outlier di menu Analisis sebelum memutuskan dibatasi atau dipertahankan.")
    if summary["target_candidates"]:
        target = summary["target_candidates"][0]
        steps.append(
            f"Jika tujuannya prediksi, konfirmasi '{target['column']}' sebagai target ({target['suggested_task']}) di menu ML."
        )
    elif summary["datetime_columns"] and summary["numeric_columns"]:
        steps.append("Ada kolom waktu dan numerik: forecasting time-series bisa dipertimbangkan.")
    else:
        steps.append("Tanpa target yang jelas, mulai dari EDA atau clustering untuk menemukan pola.")
    steps.append("Jalankan Analisis lengkap DORA untuk statistik, uji, dan visualisasi yang lebih rinci.")
    return steps[:6]


def _round(value: Any, digits: int = 4) -> float | int | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    if number.is_integer() and abs(number) < 1e15:
        return int(number)
    magnitude = abs(number)
    if magnitude >= 1000:
        return round(number, 2)
    return float(f"{number:.{digits}g}")


def _pct(part: int | float, whole: int | float) -> float:
    if not whole:
        return 0.0
    return round(100.0 * float(part) / float(whole), 2)


def _value(value: Any) -> str:
    text = str(value)
    return text if len(text) <= _VALUE_CHARS else text[: _VALUE_CHARS - 1] + "…"


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        text = f"{value:,.2f}".rstrip("0").rstrip(".")
    elif isinstance(value, int):
        text = f"{value:,}"
    else:
        return str(value)
    # Indonesian separators: 1.234,5
    return text.replace(",", "_").replace(".", ",").replace("_", ".")
