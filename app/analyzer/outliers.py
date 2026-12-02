import numpy as np
import pandas as pd


class OutlierAnalyzer:
    """Detect numerical outliers.

    ``method="iqr"`` (default, Tukey fences) keeps the original result shape.
    ``method="mad"`` uses the modified z-score, which is steadier on skewed
    data because the median and MAD are barely moved by the tail itself.
    ``analyze_multivariate`` finds rows that are unusual only in combination.
    """

    METHODS = ("iqr", "mad")
    MAD_THRESHOLD = 3.5
    SKEW_NOTE_THRESHOLD = 1.0

    def analyze(self, dataframe: pd.DataFrame, method: str = "iqr") -> list[dict]:
        if method not in self.METHODS:
            raise ValueError(
                f"Metode outlier '{method}' tidak dikenal; pilih salah satu dari {self.METHODS}."
            )
        results = []

        numeric_columns = dataframe.select_dtypes(
            include=["number"]
        ).columns
        numeric_columns = [
            column for column in numeric_columns
            if not pd.api.types.is_bool_dtype(dataframe[column].dtype)
        ]

        for column in numeric_columns:
            series = dataframe[column].dropna()
            try:
                series = series[np.isfinite(series.to_numpy(dtype=float))]
            except (TypeError, ValueError, OverflowError):
                continue

            if series.empty:
                continue

            entry = self._mad(series) if method == "mad" else self._iqr(series)
            entry["column"] = str(column)
            entry["method"] = method
            entry["outlier_percentage"] = entry["outlier_count"] / len(series) * 100

            skew = float(series.skew()) if len(series) > 2 else 0.0
            if np.isfinite(skew):
                entry["skewness"] = round(skew, 3)
                if method == "iqr" and abs(skew) >= self.SKEW_NOTE_THRESHOLD:
                    entry["note"] = (
                        "Distribusi miring; IQR cenderung menandai ekor panjang yang wajar. "
                        "Bandingkan dengan method='mad' atau transformasi log."
                    )
            results.append(entry)

        return results

    @staticmethod
    def _iqr(series: pd.Series) -> dict:
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - (1.5 * iqr)
        upper_bound = q3 + (1.5 * iqr)
        count = int(((series < lower_bound) | (series > upper_bound)).sum())
        return {
            "outlier_count": count,
            "lower_bound": float(lower_bound),
            "upper_bound": float(upper_bound),
        }

    @classmethod
    def _mad(cls, series: pd.Series) -> dict:
        median = float(series.median())
        mad = float((series - median).abs().median())
        if mad == 0.0:
            # More than half the values are identical; fall back to the mean
            # absolute deviation so a lone extreme value is still visible.
            scale = 1.253314 * float((series - median).abs().mean())
        else:
            scale = 1.4826 * mad
        if scale == 0.0:
            return {"outlier_count": 0, "lower_bound": median, "upper_bound": median}
        half_width = cls.MAD_THRESHOLD * scale
        lower, upper = median - half_width, median + half_width
        count = int(((series < lower) | (series > upper)).sum())
        return {"outlier_count": count, "lower_bound": lower, "upper_bound": upper}

    def analyze_multivariate(
        self,
        dataframe: pd.DataFrame,
        contamination: float = 0.05,
        random_state: int = 42,
        max_rows: int = 20_000,
    ) -> dict:
        """Flag rows isolated across several numeric columns at once.

        Isolation Forest is unsupervised: ``contamination`` is the share of
        rows the user is willing to review, not an estimate of the true rate.
        """
        from sklearn.ensemble import IsolationForest

        numeric = dataframe.select_dtypes(include=["number"])
        numeric = numeric.loc[
            :, [c for c in numeric.columns if not pd.api.types.is_bool_dtype(numeric[c])]
        ]
        numeric = numeric.replace([np.inf, -np.inf], np.nan)
        usable = [
            c for c in numeric.columns
            if numeric[c].notna().sum() >= 10 and numeric[c].nunique() > 1
        ]
        if len(usable) < 2:
            return {
                "status": "NOT_EVALUABLE",
                "reason": "Dibutuhkan minimal dua kolom numerik dengan variasi.",
                "outlier_count": 0,
            }
        complete = numeric[usable].dropna()
        if len(complete) < 20:
            return {
                "status": "NOT_EVALUABLE",
                "reason": "Kurang dari 20 baris lengkap.",
                "outlier_count": 0,
            }
        if len(complete) > max_rows:
            complete = complete.sample(max_rows, random_state=random_state)
        model = IsolationForest(contamination=contamination, random_state=random_state)
        flags = model.fit_predict(complete)
        scores = model.score_samples(complete)
        order = np.argsort(scores)
        flagged = int((flags == -1).sum())
        return {
            "status": "EVALUATED",
            "columns": [str(c) for c in usable],
            "rows_used": int(len(complete)),
            "contamination": contamination,
            "outlier_count": flagged,
            "outlier_percentage": float(flagged / len(complete) * 100),
            "most_isolated_rows": [int(i) for i in complete.index[order[:10]]],
        }
