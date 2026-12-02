"""Bounded descriptive relationships for mixed-type tabular data."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


class RelationshipAnalyzer:
    """Compute covariance and categorical association matrices for EDA.

    These summaries are descriptive. Cramer's V is not a significance test,
    and neither matrix supports causal conclusions.
    """

    MAX_NUMERIC_COLUMNS = 30
    MAX_CATEGORICAL_COLUMNS = 20
    MAX_CATEGORY_LEVELS = 20
    MAX_ASSOCIATION_ROWS = 20_000

    def covariance(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Return sample covariance for finite, non-boolean numeric columns."""
        if dataframe is None or dataframe.empty:
            return pd.DataFrame()
        # Use the same deterministic, bounded row sample as categorical
        # associations so a covariance chart remains responsive on large data.
        numeric = self._numeric_frame(self._sample(dataframe))
        if numeric.shape[1] < 2:
            return pd.DataFrame()
        return numeric.cov(min_periods=2)

    def categorical_associations(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Return bias-corrected Cramer's V for suitable categorical columns.

        Numeric columns are deliberately excluded because their integer values
        may represent measurements or identifiers. At most 20,000 evenly
        spaced rows and 20 levels per column are considered to bound work.
        """
        if dataframe is None or dataframe.empty:
            return pd.DataFrame()

        sample = self._sample(dataframe)
        candidates = []
        for column in dataframe.columns:
            series = sample[column]
            dtype = series.dtype
            is_category = (
                pd.api.types.is_object_dtype(dtype)
                or pd.api.types.is_string_dtype(dtype)
                or isinstance(dtype, pd.CategoricalDtype)
                or pd.api.types.is_bool_dtype(dtype)
            )
            if not is_category:
                continue
            try:
                levels = int(series.nunique(dropna=True))
            except (TypeError, ValueError):
                continue
            if 2 <= levels <= self.MAX_CATEGORY_LEVELS:
                candidates.append(column)
            if len(candidates) >= self.MAX_CATEGORICAL_COLUMNS:
                break

        if len(candidates) < 2:
            return pd.DataFrame()

        result = pd.DataFrame(np.nan, index=candidates, columns=candidates, dtype=float)
        for index, left in enumerate(candidates):
            result.loc[left, left] = 1.0
            for right in candidates[index + 1 :]:
                pair = sample[[left, right]].dropna()
                try:
                    table = pd.crosstab(pair[left], pair[right])
                except (TypeError, ValueError):
                    continue
                association = self._cramers_v(table.to_numpy(dtype=float))
                result.loc[left, right] = association
                result.loc[right, left] = association
        return result

    def rank_correlation(self, dataframe: pd.DataFrame, method: str = "spearman") -> pd.DataFrame:
        """Spearman or Kendall correlation; catches monotonic, non-linear trends."""
        if method not in {"spearman", "kendall"}:
            raise ValueError("method harus 'spearman' atau 'kendall'.")
        if dataframe is None or dataframe.empty:
            return pd.DataFrame()
        numeric = self._numeric_frame(self._sample(dataframe))
        if numeric.shape[1] < 2:
            return pd.DataFrame()
        return numeric.corr(method=method, min_periods=3)

    def mutual_information(self, dataframe: pd.DataFrame, target: str) -> pd.DataFrame:
        """Mutual information of each feature with ``target`` (non-linear, any type).

        A numeric target with more than 15 distinct values is treated as
        continuous, otherwise as classes. Categorical features are ordinal
        encoded. Scores are descriptive (nats), not significance tests.
        """
        from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

        empty = pd.DataFrame(columns=["feature", "mutual_information"])
        if dataframe is None or dataframe.empty or target not in dataframe.columns:
            return empty
        sample = self._sample(dataframe).dropna(subset=[target])
        y = sample[target]
        features = [c for c in sample.columns if c != target][: self.MAX_NUMERIC_COLUMNS * 3]
        if not features or len(sample) < 10:
            return empty
        X = pd.DataFrame(index=sample.index)
        discrete = []
        for column in features:
            col = sample[column]
            if pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col):
                col = pd.to_numeric(col, errors="coerce").replace([np.inf, -np.inf], np.nan)
                X[column] = col.fillna(col.median() if col.notna().any() else 0.0)
                discrete.append(False)
            else:
                X[column] = pd.factorize(col.astype(str))[0]
                discrete.append(True)
        if pd.api.types.is_numeric_dtype(y) and y.nunique() > 15:
            y_values = pd.to_numeric(y, errors="coerce").replace([np.inf, -np.inf], np.nan)
            keep = y_values.notna()
            scores = mutual_info_regression(
                X[keep], y_values[keep], discrete_features=discrete, random_state=42
            )
        else:
            scores = mutual_info_classif(
                X, pd.factorize(y.astype(str))[0], discrete_features=discrete, random_state=42
            )
        frame = pd.DataFrame({"feature": features, "mutual_information": np.round(scores, 6)})
        return frame.sort_values("mutual_information", ascending=False).reset_index(drop=True)

    @classmethod
    def _numeric_frame(cls, dataframe: pd.DataFrame) -> pd.DataFrame:
        if dataframe is None or dataframe.empty:
            return pd.DataFrame()
        columns = [
            column
            for column in dataframe.columns
            if pd.api.types.is_numeric_dtype(dataframe[column])
            and not pd.api.types.is_bool_dtype(dataframe[column])
            and not pd.api.types.is_complex_dtype(dataframe[column])
        ][: cls.MAX_NUMERIC_COLUMNS]
        if len(columns) < 2:
            return pd.DataFrame()
        numeric = dataframe.loc[:, columns].copy()
        for column in columns:
            numeric[column] = pd.to_numeric(numeric[column], errors="coerce")
            numeric[column] = numeric[column].where(np.isfinite(numeric[column]))
        return numeric

    @classmethod
    def _sample(cls, dataframe: pd.DataFrame) -> pd.DataFrame:
        if len(dataframe) <= cls.MAX_ASSOCIATION_ROWS:
            return dataframe
        step = math.ceil(len(dataframe) / cls.MAX_ASSOCIATION_ROWS)
        return dataframe.iloc[::step].head(cls.MAX_ASSOCIATION_ROWS)

    @staticmethod
    def _cramers_v(table: np.ndarray) -> float:
        """Calculate finite, bias-corrected Cramer's V from a contingency table."""
        if table.ndim != 2 or min(table.shape) < 2:
            return float("nan")
        n = float(table.sum())
        if n <= 1 or not np.isfinite(table).all():
            return float("nan")

        try:
            from scipy.stats import chi2_contingency

            chi_squared = float(chi2_contingency(table, correction=False)[0])
        except (ValueError, FloatingPointError):
            return float("nan")

        rows, columns = table.shape
        phi_squared = chi_squared / n
        corrected_phi_squared = max(
            0.0,
            phi_squared - ((columns - 1) * (rows - 1)) / (n - 1),
        )
        corrected_rows = rows - ((rows - 1) ** 2) / (n - 1)
        corrected_columns = columns - ((columns - 1) ** 2) / (n - 1)
        denominator = min(corrected_rows - 1, corrected_columns - 1)
        if denominator <= 0:
            return float("nan")
        value = math.sqrt(corrected_phi_squared / denominator)
        return float(value) if math.isfinite(value) else float("nan")
