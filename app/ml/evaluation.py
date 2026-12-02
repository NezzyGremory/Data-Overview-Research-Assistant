from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
)
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    RandomizedSearchCV,
    StratifiedGroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_validate,
    train_test_split,
)
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from app.ml.registry import ModelRegistry, CandidateModelSelector


def _numeric_feature_columns(frame: pd.DataFrame) -> list:
    return frame.select_dtypes(include=["number"]).columns.tolist()


def _categorical_feature_columns(frame: pd.DataFrame) -> list:
    return [
        column for column in frame.columns
        if pd.api.types.is_object_dtype(frame[column])
        or pd.api.types.is_string_dtype(frame[column])
        or isinstance(frame[column].dtype, pd.CategoricalDtype)
        or pd.api.types.is_bool_dtype(frame[column])
    ]


class _FoldFeaturePreparation(BaseEstimator, TransformerMixin):
    """Learn feature inclusion and date expansion only from a training fold."""

    def fit(self, X: pd.DataFrame, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Feature preparation membutuhkan DataFrame.")
        self.date_columns_ = []
        for column in X.columns:
            if MLEvaluator._looks_datetime(X[column]):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    parsed = pd.to_datetime(X[column], errors="coerce")
                if parsed.notna().mean() >= 0.8:
                    self.date_columns_.append(column)
        prepared = MLEvaluator._prepare_features(X)
        self.feature_columns_ = prepared.columns.tolist()
        if not self.feature_columns_:
            raise ValueError("Tidak ada fitur yang dapat digunakan pada training fold.")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Feature preparation membutuhkan DataFrame.")
        transformed = X.copy()
        for column in self.date_columns_:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parsed = pd.to_datetime(transformed[column], errors="coerce")
            transformed[f"{column}_year"] = parsed.dt.year
            transformed[f"{column}_month"] = parsed.dt.month
            transformed[f"{column}_day"] = parsed.dt.day
            transformed = transformed.drop(columns=[column])
        numeric_columns = transformed.select_dtypes(include=["number"]).columns
        if len(numeric_columns):
            transformed.loc[:, numeric_columns] = transformed.loc[:, numeric_columns].replace(
                [np.inf, -np.inf], np.nan
            )
        return transformed.loc[:, self.feature_columns_]


TUNING_GRIDS: Dict[str, Dict[str, list]] = {
    "logistic_regression": {"C": [0.01, 0.1, 1.0, 10.0, 100.0]},
    "ridge_regression": {"alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
    "lasso_regression": {"alpha": [0.0001, 0.001, 0.01, 0.1, 1.0]},
    "elasticnet_regression": {"alpha": [0.001, 0.01, 0.1, 1.0], "l1_ratio": [0.1, 0.5, 0.9]},
    "decision_tree_classifier": {"max_depth": [3, 5, 8, 12, None], "min_samples_leaf": [1, 3, 5, 10]},
    "decision_tree_regressor": {"max_depth": [3, 5, 8, 12, None], "min_samples_leaf": [1, 3, 5, 10]},
    "random_forest_classifier": {"n_estimators": [100, 200, 300], "max_depth": [None, 6, 12], "min_samples_leaf": [1, 3, 5]},
    "random_forest_regressor": {"n_estimators": [100, 200, 300], "max_depth": [None, 6, 12], "min_samples_leaf": [1, 3, 5]},
    "extra_trees_classifier": {"n_estimators": [100, 200, 300], "max_depth": [None, 6, 12], "min_samples_leaf": [1, 3, 5]},
    "extra_trees_regressor": {"n_estimators": [100, 200, 300], "max_depth": [None, 6, 12], "min_samples_leaf": [1, 3, 5]},
    "gradient_boosting_classifier": {"n_estimators": [100, 200], "learning_rate": [0.03, 0.1, 0.2], "max_depth": [2, 3, 4]},
    "gradient_boosting_regressor": {"n_estimators": [100, 200], "learning_rate": [0.03, 0.1, 0.2], "max_depth": [2, 3, 4]},
    "hist_gradient_boosting_classifier": {"learning_rate": [0.03, 0.1, 0.2], "max_leaf_nodes": [15, 31, 63]},
    "hist_gradient_boosting_regressor": {"learning_rate": [0.03, 0.1, 0.2], "max_leaf_nodes": [15, 31, 63]},
    "adaboost_classifier": {"n_estimators": [50, 100, 200], "learning_rate": [0.1, 0.5, 1.0]},
    "adaboost_regressor": {"n_estimators": [50, 100, 200], "learning_rate": [0.1, 0.5, 1.0]},
    "svm_classifier": {"C": [0.1, 1.0, 10.0], "gamma": ["scale", "auto"]},
    "svr": {"C": [0.1, 1.0, 10.0], "gamma": ["scale", "auto"]},
    "knn_classifier": {"n_neighbors": [3, 5, 9, 15], "weights": ["uniform", "distance"]},
    "knn_regressor": {"n_neighbors": [3, 5, 9, 15], "weights": ["uniform", "distance"]},
    "xgboost_classifier": {"n_estimators": [100, 200], "max_depth": [3, 5, 7], "learning_rate": [0.03, 0.1, 0.2]},
    "xgboost_regressor": {"n_estimators": [100, 200], "max_depth": [3, 5, 7], "learning_rate": [0.03, 0.1, 0.2]},
    "lightgbm_classifier": {"n_estimators": [100, 200], "num_leaves": [15, 31, 63], "learning_rate": [0.03, 0.1, 0.2]},
    "lightgbm_regressor": {"n_estimators": [100, 200], "num_leaves": [15, 31, 63], "learning_rate": [0.03, 0.1, 0.2]},
    "catboost_classifier": {"depth": [4, 6, 8], "learning_rate": [0.03, 0.1, 0.2]},
    "catboost_regressor": {"depth": [4, 6, 8], "learning_rate": [0.03, 0.1, 0.2]},
}


class MLEvaluator:
    """
    Empirical Machine Learning Evaluator.

    Trains, validates, and compares actual ML models on the user's dataset.
    Supported Tasks:
    - Binary Classification
    - Multiclass Classification
    - Regression
    - Clustering (Unsupervised)
    - Anomaly Detection (Unsupervised)

    All evaluations use leakage-safe ColumnTransformer + Pipeline.
    """

    CLASSIFICATION_METHODS = [
        "random_forest_classifier",
        "gradient_boosting_classifier",
        "logistic_regression",
        "hist_gradient_boosting_classifier",
        "decision_tree_classifier",
        "svm_classifier",
        "knn_classifier",
        "extra_trees_classifier",
    ]

    REGRESSION_METHODS = [
        "random_forest_regressor",
        "gradient_boosting_regressor",
        "linear_regression",
        "ridge_regression",
        "lasso_regression",
        "hist_gradient_boosting_regressor",
        "decision_tree_regressor",
        "extra_trees_regressor",
    ]

    CLUSTERING_METHODS = [
        "kmeans",
        "agglomerative_clustering",
        "dbscan",
        "gaussian_mixture",
        "minibatch_kmeans",
        "birch",
    ]

    ANOMALY_METHODS = [
        "isolation_forest",
        "local_outlier_factor",
        "one_class_svm",
        "elliptic_envelope",
    ]

    def __init__(
        self,
        test_size: float = 0.2,
        random_state: int = 42,
        cv: int = 3,
        max_cv_rows: int = 20_000,
        n_jobs: int = 1,
        tune: bool = False,
        tune_iterations: int = 8,
    ) -> None:
        self.tune = tune
        self.tune_iterations = tune_iterations
        self._tune_ctx = None
        self.test_size = test_size
        self.random_state = random_state
        self.cv = cv
        self.max_cv_rows = max_cv_rows
        self.n_jobs = n_jobs

    # =========================================================
    # PUBLIC API
    # =========================================================

    def evaluate(
        self,
        dataframe: pd.DataFrame,
        target: Optional[str] = None,
        task: str = "binary_classification",
        methods: Optional[List[str]] = None,
        time_column: Optional[str] = None,
        group_column: Optional[str] = None,
    ) -> Dict[str, Any]:
        if dataframe is None or dataframe.empty:
            return self._error("Dataset kosong.")

        supported = {
            "binary_classification",
            "multiclass_classification",
            "regression",
            "clustering",
            "anomaly_detection",
            "time_series_forecasting",
        }
        if task not in supported:
            return self._error(f"Task '{task}' belum didukung evaluator.")

        if task == "time_series_forecasting":
            return self._evaluate_forecasting(dataframe, target, time_column, methods)

        # -----------------------------------------------------
        # UNSUPERVISED TASKS (No target required)
        # -----------------------------------------------------
        if task == "clustering":
            data = dataframe.copy()
            if target and target in data.columns:
                data = data.drop(columns=[target])
            X = self._prepare_features(data)
            if X.shape[1] < 2:
                return self._error("Clustering membutuhkan minimal 2 fitur numerik.")
            requested = CandidateModelSelector.select_candidates(
                task="clustering",
                n_rows=len(X),
                n_cols=X.shape[1],
                requested_methods=methods,
            )
            if methods and not requested:
                return self._error("Algoritma clustering yang dipilih tidak tersedia.")
            requested = requested or self.CLUSTERING_METHODS
            return self._evaluate_clustering(X, requested)

        if task == "anomaly_detection":
            data = dataframe.copy()
            if target and target in data.columns:
                data = data.drop(columns=[target])
            X = self._prepare_features(data)
            if X.shape[1] < 1:
                return self._error("Deteksi anomali membutuhkan minimal 1 fitur yang dapat digunakan.")
            requested = CandidateModelSelector.select_candidates(
                task="anomaly_detection",
                n_rows=len(X),
                n_cols=X.shape[1],
                requested_methods=methods,
            )
            if methods and not requested:
                return self._error("Algoritma deteksi anomali yang dipilih tidak tersedia.")
            requested = requested or self.ANOMALY_METHODS
            return self._evaluate_anomaly_detection(X, requested)

        # -----------------------------------------------------
        # SUPERVISED TASKS (Target required)
        # -----------------------------------------------------
        if not target or target not in dataframe.columns:
            return self._error(f"Target '{target}' tidak ditemukan dalam dataset.")

        data = dataframe.copy()
        data = data.dropna(subset=[target]).reset_index(drop=True)

        split_mode, split_column = "random", None
        if group_column and time_column:
            return self._error("Pilih kolom grup atau kolom waktu, tidak keduanya sekaligus.")
        if group_column or time_column:
            split_column = group_column or time_column
            split_mode = "group" if group_column else "time"
            if split_column not in data.columns:
                return self._error(f"Kolom '{split_column}' tidak ditemukan dalam dataset.")
            if split_column == target:
                return self._error("Kolom grup/waktu tidak boleh sama dengan target.")
            if split_mode == "group":
                data = data.dropna(subset=[split_column]).reset_index(drop=True)
            else:
                order = self._time_order(data[split_column])
                if order is None:
                    return self._error(f"Kolom waktu '{split_column}' tidak dapat dibaca sebagai tanggal atau angka.")
                data = data.loc[order].reset_index(drop=True)

        if len(data) < 10:
            return self._error("Dataset terlalu kecil untuk evaluation yang stabil.")

        X = data.drop(columns=[target])
        y = data[target]
        split = (split_mode, split_column)

        if X.shape[1] == 0:
            return self._error("Tidak terdapat feature yang dapat digunakan.")

        target_copies = [column for column in X.columns if X[column].equals(y)]
        if target_copies:
            X = X.drop(columns=target_copies)
        if X.shape[1] == 0:
            return self._error("Semua fitur identik dengan target; training dihentikan untuk mencegah kebocoran target.")

        if task == "regression":
            if not pd.api.types.is_numeric_dtype(y):
                return self._error("Target regression harus berupa nilai numerik.")
            finite_target = np.isfinite(y.to_numpy(dtype=float))
            if not finite_target.all():
                X = X.iloc[finite_target].reset_index(drop=True)
                y = y.iloc[finite_target].reset_index(drop=True)
            if len(X) < 10:
                return self._error("Target regression memiliki kurang dari 10 nilai numerik finite.")

            requested = CandidateModelSelector.select_candidates(
                task="regression",
                n_rows=len(X),
                n_cols=X.shape[1],
                requested_methods=methods,
            )
            if methods and not requested:
                return self._error("Algoritma regresi yang dipilih tidak tersedia.")
            requested = requested or self.REGRESSION_METHODS
            return self._finish_supervised(X, y, task, requested, target_copies, split)

        class_count = int(y.nunique(dropna=True))
        if class_count < 2:
            return self._error("Target classification harus memiliki minimal 2 kelas.")

        if task == "binary_classification" and class_count != 2:
            return self._error("Binary classification membutuhkan tepat 2 kelas.")

        if task == "multiclass_classification" and class_count < 3:
            return self._error("Multiclass classification membutuhkan minimal 3 kelas.")

        requested = CandidateModelSelector.select_candidates(
            task=task,
            n_rows=len(X),
            n_cols=X.shape[1],
            requested_methods=methods,
        )
        if methods and not requested:
            return self._error("Algoritma klasifikasi yang dipilih tidak tersedia.")
        requested = requested or self.CLASSIFICATION_METHODS
        return self._finish_supervised(X, y, task, requested, target_copies, split)

    def _finish_supervised(
        self, X, y, task, methods, target_copies, split,
    ) -> Dict[str, Any]:
        """Run the supervised evaluation and attach leakage notes."""
        mode, column = split
        feature_view = X.drop(columns=[column]) if column in X.columns else X
        leakage = self._leakage_warnings(feature_view, y, task)
        tuning_note = None
        self._tune_ctx = None
        if self.tune:
            if mode == "group":
                tuning_note = "Tuning belum didukung untuk mode grup (pemilihan inner-CV akan melanggar batas grup); dilewati."
            else:
                self._tune_ctx = {"classification": task != "regression", "mode": mode}
        try:
            result = self._evaluate_supervised(X, y, task, methods, split=split)
        finally:
            self._tune_ctx = None
        result["tuning"] = {
            "enabled": bool(self.tune and tuning_note is None),
            "iterations": self.tune_iterations if self.tune and tuning_note is None else 0,
            "inner_cv": 3,
            "note": tuning_note or (
                "Pencarian acak di dalam setiap fold latih (nested CV); skor tidak memakai data uji fold. "
                "Praproses di-fit pada fold latih luar, sehingga pemilihan parameter dalam sedikit optimistis, bukan skor luar."
                if self.tune else ""
            ),
        }
        result["excluded_target_copies"] = [str(c) for c in target_copies]
        result["leakage_warnings"] = leakage
        if target_copies:
            result["message"] += " Fitur yang identik dengan target dikeluarkan: " + ", ".join(map(str, target_copies)) + "."
        if leakage:
            result["message"] += (
                " Peringatan potensi kebocoran target pada kolom: "
                + ", ".join(w["column"] for w in leakage)
                + ". Kolom ini tidak dikeluarkan; periksa apakah nilainya baru diketahui setelah target terjadi."
            )
        return result

    def _evaluate_supervised(
        self, X: pd.DataFrame, y: pd.Series, task: str, methods: List[str],
        split: tuple = ("random", None),
    ) -> Dict[str, Any]:
        """Rank on development data, then evaluate the winner on an untouched test set."""
        mode, column = split
        groups = None
        times = None
        if mode != "random":
            raw = X[column]
            X = X.drop(columns=[column])
            if mode == "group":
                groups = raw.astype(str).reset_index(drop=True)
            else:
                times = raw.reset_index(drop=True)
            X = X.reset_index(drop=True)
            y = y.reset_index(drop=True)
            if X.shape[1] == 0:
                return self._error("Tidak terdapat feature selain kolom grup/waktu.")

        source_rows = len(X)
        if len(X) > self.max_cv_rows:
            if mode == "group":
                keep = self._sample_group_rows(groups, self.max_cv_rows)
                X, y, groups = X.iloc[keep], y.iloc[keep], groups.iloc[keep]
            elif mode == "time":
                # Evenly spaced positions keep the chronological order intact.
                keep = np.unique(np.linspace(0, len(X) - 1, self.max_cv_rows).astype(int))
                X, y, times = X.iloc[keep], y.iloc[keep], times.iloc[keep]
            elif task == "regression":
                positions = np.random.RandomState(self.random_state).choice(
                    len(X), size=self.max_cv_rows, replace=False
                )
                X = X.iloc[positions].reset_index(drop=True)
                y = y.iloc[positions].reset_index(drop=True)
            else:
                X, y = self._stratified_sample(X, y, self.max_cv_rows)
                X = X.reset_index(drop=True)
                y = y.reset_index(drop=True)
            X = X.reset_index(drop=True)
            y = y.reset_index(drop=True)
            if groups is not None:
                groups = groups.reset_index(drop=True)
            if times is not None:
                times = times.reset_index(drop=True)

        is_classification = task != "regression"
        holdout_reason = None
        if len(X) < 50:
            holdout_reason = "Minimal 50 baris diperlukan untuk uji akhir terpisah."
        elif is_classification and int(y.value_counts(dropna=False).min()) < 5:
            holdout_reason = "Setiap kelas memerlukan minimal 5 baris untuk uji akhir terpisah."
        elif mode == "group" and groups.nunique() < 5:
            holdout_reason = "Minimal 5 grup berbeda diperlukan untuk uji akhir terpisah."

        X_train, y_train, groups_train = X, y, groups
        X_test = y_test = None
        holdout_detail: Dict[str, Any] = {}
        if holdout_reason is None:
            try:
                (X_train, X_test, y_train, y_test,
                 groups_train, holdout_detail) = self._holdout_split(
                    X, y, task, mode, groups, times,
                )
            except ValueError as exc:
                holdout_reason = f"Pemisahan uji akhir tidak memenuhi syarat: {exc}"

        if is_classification:
            result = self._evaluate_classification(
                X_train, y_train, task, methods, mode=mode, groups=groups_train,
            )
        else:
            result = self._evaluate_regression(
                X_train, y_train, methods, mode=mode, groups=groups_train,
            )
        result["split"] = {"mode": mode, "column": column}

        result["dataset"] = {
            "rows": source_rows, "evaluated_rows": len(X),
            "selection_rows": len(X_train), "test_rows": len(X_test) if X_test is not None else 0,
            "features": X.shape[1],
        }
        result["selection_basis"] = result.get("validation")
        result["final_test"] = {
            "status": "NOT_AVAILABLE", "reason": holdout_reason or "Tidak ada model yang berhasil dievaluasi."
        }
        if source_rows > len(X):
            result["message"] += f" Sampel acak {len(X):,} dari {source_rows:,} baris digunakan."
        if X_test is None or not result.get("results"):
            result["message"] += f" Uji akhir belum tersedia: {result['final_test']['reason']}"
            return result

        best = result["results"][0]
        method_id = best["method_id"]
        try:
            model = self._get_model_instance(method_id)
            pipe = self._pipeline(X_train, model, method_id)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipe.fit(X_train, y_train)
                predictions = pipe.predict(X_test)
            if is_classification:
                metrics = self._classification_metrics(y_test, predictions)
            else:
                metrics = {
                    "mae": round(float(mean_absolute_error(y_test, predictions)), 4),
                    "rmse": round(float(np.sqrt(mean_squared_error(y_test, predictions))), 4),
                    "r2_score": round(float(r2_score(y_test, predictions)), 4),
                }
            result["final_test"] = {
                "status": "EVALUATED", "method_id": method_id, "method": best["method"],
                "metrics": metrics,
                "validation": {
                    "random": "independent_holdout",
                    "group": "group_holdout",
                    "time": "temporal_holdout",
                }[mode],
                **holdout_detail,
                "train_rows": len(X_train), "test_rows": len(X_test),
                "test_size": self.test_size, "random_state": self.random_state,
                "selection_basis": result["selection_basis"],
                "tuned": hasattr(pipe.named_steps["model"], "best_params_"),
                "best_params": self._jsonable(getattr(pipe.named_steps["model"], "best_params_", None)),
                "feature_importance": self._permutation_importance(
                    pipe, X_test, y_test, is_classification,
                ),
            }
            result["message"] += " Model teratas diuji sekali pada data akhir yang tidak dipakai memilih model."
        except Exception as exc:
            result["final_test"] = {
                "status": "FAILED", "method_id": method_id,
                "reason": f"Uji akhir gagal: {exc}",
            }
            result["message"] += f" {result['final_test']['reason']}"
        return result

    # =========================================================
    # TIME-SERIES FORECASTING
    # =========================================================
    def _evaluate_forecasting(
        self,
        dataframe: pd.DataFrame,
        target: Optional[str],
        time_column: Optional[str],
        methods: Optional[List[str]],
    ) -> Dict[str, Any]:
        if not target or target not in dataframe.columns:
            return self._error("Pilih kolom target numerik untuk forecasting.")
        if not pd.api.types.is_numeric_dtype(dataframe[target]):
            return self._error("Target forecasting harus berupa nilai numerik.")
        if not time_column or time_column not in dataframe.columns:
            time_column = next(
                (column for column in dataframe.columns if self._looks_datetime(dataframe[column])),
                None,
            )
        if not time_column:
            return self._error("Pilih kolom tanggal atau waktu untuk forecasting.")
        if time_column == target:
            return self._error("Kolom target dan kolom waktu harus berbeda.")

        frame = dataframe[[time_column, target]].copy()
        frame[time_column] = pd.to_datetime(frame[time_column], errors="coerce")
        frame[target] = pd.to_numeric(frame[target], errors="coerce")
        frame = frame.dropna().sort_values(time_column, kind="stable")
        if len(frame) < 10:
            return self._error("Forecasting membutuhkan minimal 10 baris bertanggal dan bernilai numerik.")

        holdout = max(1, int(np.ceil(len(frame) * self.test_size)))
        split_at = len(frame) - holdout
        if split_at < 3:
            return self._error("Data training forecasting terlalu sedikit.")
        train = frame[target].iloc[:split_at].to_numpy(dtype=float)
        actual = frame[target].iloc[split_at:].to_numpy(dtype=float)
        requested = methods or ["naive", "seasonal_naive"]
        labels = {
            "naive": "Naive Forecast",
            "seasonal_naive": "Seasonal Naive",
            "arima": "ARIMA",
            "exponential_smoothing": "Exponential Smoothing",
            "sarimax": "SARIMAX",
        }
        results = []
        failed = []
        for method in requested:
            if method not in labels:
                failed.append({"method_id": method, "error": "Metode forecasting tidak dikenal."})
                continue
            try:
                if method == "naive":
                    predictions = np.full(len(actual), train[-1], dtype=float)
                elif method == "seasonal_naive":
                    period = min(12, len(train))
                    predictions = np.asarray(
                        [train[-period + index % period] for index in range(len(actual))],
                        dtype=float,
                    )
                elif method == "arima":
                    from statsmodels.tsa.arima.model import ARIMA
                    predictions = np.asarray(ARIMA(train, order=(1, 1, 1)).fit().forecast(len(actual)))
                elif method == "exponential_smoothing":
                    from statsmodels.tsa.holtwinters import ExponentialSmoothing
                    predictions = np.asarray(ExponentialSmoothing(train).fit().forecast(len(actual)))
                else:
                    from statsmodels.tsa.statespace.sarimax import SARIMAX
                    predictions = np.asarray(
                    SARIMAX(train, order=(1, 1, 1), seasonal_order=(1, 0, 0, max(2, min(12, len(train) // 2)))).fit(disp=False).forecast(len(actual))
                    )
                error = actual - predictions
                nonzero = np.abs(actual) > np.finfo(float).eps
                metrics = {
                    "mae": round(float(np.mean(np.abs(error))), 4),
                    "rmse": round(float(np.sqrt(np.mean(np.square(error)))), 4),
                    "mape": round(float(np.mean(np.abs(error[nonzero] / actual[nonzero])) * 100), 2)
                    if nonzero.any() else None,
                }
                results.append({
                    "method_id": method,
                    "method": labels[method],
                    "status": "EVALUATED",
                    "metrics": metrics,
                    "validation": "chronological_holdout",
                    "folds": None,
                })
            except Exception as exc:
                failed.append({"method_id": method, "error": str(exc)})

        results.sort(key=lambda item: (item["metrics"]["mae"], item["metrics"]["rmse"]))
        return {
            "status": "EVALUATION" if results else "FAILED",
            "task": "time_series_forecasting",
            "target": target,
            "time_column": time_column,
            "dataset": {"rows": len(frame), "features": 1},
            "validation": "chronological_holdout",
            "folds": None,
            "metrics_used": ["mae", "rmse", "mape"],
            "ranking_metric": "mae",
            "results": results,
            "failed_methods": failed,
            "result_count": len(results),
            "message": "Model forecasting diuji pada bagian waktu terbaru tanpa mengacak urutan data.",
        }


    # =========================================================
    # CLASSIFICATION
    # =========================================================

    def _evaluate_classification(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        task: str,
        methods: List[str],
        mode: str = "random",
        groups: Optional[pd.Series] = None,
    ) -> Dict[str, Any]:
        data_note = ""

        if len(X) > self.max_cv_rows and mode == "random":
            X, y = self._stratified_sample(X, y, self.max_cv_rows)
            data_note = f" Evaluasi menggunakan sampel {len(X):,} baris karena dataset sangat besar."

        min_class = int(y.value_counts(dropna=False).min())
        splitter, folds, use_cv, validation_name = self._cv_plan(
            mode, y, groups, classification=True, max_folds=min_class,
        )
        cv_groups = groups if mode == "group" else None
        baseline = self._baseline(X, y, splitter, cv_groups, classification=True) if use_cv else None

        scoring = {
            "accuracy": "accuracy",
            "precision": "precision_weighted",
            "recall": "recall_weighted",
            "f1": "f1_weighted",
        }

        results: List[Dict[str, Any]] = []

        for method_id in methods:
            model = self._get_model_instance(method_id)
            if model is None:
                continue

            spec = ModelRegistry.get_spec(method_id)
            method_name = spec.name if spec else self._pretty_name(method_id)

            try:
                pipe = self._pipeline(X, model, method_id)
                model_scoring = dict(scoring)
                if task == "binary_classification" and (
                    hasattr(model, "predict_proba") or hasattr(model, "decision_function")
                ):
                    model_scoring["roc_auc"] = "roc_auc"
                    model_scoring["pr_auc"] = "average_precision"
                extra_metrics: Dict[str, Any] = {}
                ci95 = None

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")

                    if use_cv:
                        scores = cross_validate(
                            pipe,
                            X,
                            y,
                            cv=splitter,
                            groups=cv_groups,
                            scoring=model_scoring,
                            n_jobs=self.n_jobs,
                            error_score="raise",
                        )
                        if "test_roc_auc" in scores:
                            extra_metrics = {
                                "roc_auc": self._mean_pct(scores["test_roc_auc"]),
                                "pr_auc": self._mean_pct(scores["test_pr_auc"]),
                            }
                        ci95 = self._ci95(scores["test_f1"] * 100.0)

                        metrics = {
                            "accuracy": self._mean_pct(scores["test_accuracy"]),
                            "precision": self._mean_pct(scores["test_precision"]),
                            "recall": self._mean_pct(scores["test_recall"]),
                            "f1_score": self._mean_pct(scores["test_f1"]),
                        }
                        stability_values = scores["test_f1"] * 100.0
                        cv_std = round(float(np.std(stability_values)), 2)
                        cv_mean = metrics["f1_score"]
                    else:
                        X_train, X_test, y_train, y_test, _, _ = self._holdout_split(
                            X, y, task, mode, groups, None,
                            stratify=min_class >= 2,
                        )
                        pipe.fit(X_train, y_train)
                        predictions = pipe.predict(X_test)
                        metrics = self._classification_metrics(y_test, predictions)
                        stability_values = np.array([metrics["f1_score"]], dtype=float)
                        cv_std = 0.0
                        cv_mean = metrics["f1_score"]

                entry = {
                    "method_id": method_id,
                    "method": method_name,
                    "status": "EVALUATED",
                    "metrics": metrics,
                    "validation": validation_name if use_cv else "holdout",
                    "folds": folds if use_cv else 1,
                    "stability": cv_std,
                    "cv_mean": cv_mean,
                    "cv_std": cv_std,
                    "cv_ci95": ci95,
                    "extra_metrics": extra_metrics,
                    "beats_baseline": (
                        bool(metrics["f1_score"] > baseline["metrics"]["f1_score"])
                        if baseline else None
                    ),
                }
                results.append(entry)

            except Exception as exc:
                results.append({
                    "method_id": method_id,
                    "method": method_name,
                    "status": "FAILED",
                    "metrics": {},
                    "error": str(exc),
                })

        evaluated = [r for r in results if r.get("status") == "EVALUATED"]
        evaluated.sort(
            key=lambda r: (r["metrics"]["f1_score"], r["metrics"]["accuracy"]),
            reverse=True,
        )

        failed = [
            {"method_id": r.get("method_id"), "error": r.get("error", "Unknown error")}
            for r in results
            if r.get("status") == "FAILED"
        ]

        return {
            "status": "EVALUATION" if evaluated else "FAILED",
            "task": task,
            "target": str(y.name),
            "dataset": {"rows": len(X), "features": X.shape[1]},
            "validation": validation_name if use_cv else "holdout",
            "folds": folds if use_cv else 1,
            "metrics_used": ["accuracy", "precision", "recall", "f1_score"],
            "ranking_metric": "f1_score",
            "baseline": baseline,
            "results": evaluated,
            "failed_methods": failed,
            "result_count": len(evaluated),
            "message": (
                "Model benar-benar dilatih dan dibandingkan menggunakan "
                f"{self._validation_label(validation_name) if use_cv else 'holdout evaluation'}."
                f"{data_note}"
            ),
        }

    # =========================================================
    # REGRESSION
    # =========================================================

    def _evaluate_regression(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        methods: List[str],
        mode: str = "random",
        groups: Optional[pd.Series] = None,
    ) -> Dict[str, Any]:
        data_note = ""

        if len(X) > self.max_cv_rows and mode == "random":
            X = X.sample(self.max_cv_rows, random_state=self.random_state)
            y = y.loc[X.index]
            data_note = f" Evaluasi menggunakan sampel {len(X):,} baris karena dataset sangat besar."

        splitter, folds, use_cv, validation_name = self._cv_plan(
            mode, y, groups, classification=False, max_folds=len(X),
        )
        cv_groups = groups if mode == "group" else None
        baseline = self._baseline(X, y, splitter, cv_groups, classification=False) if use_cv else None

        scoring = {
            "mae": "neg_mean_absolute_error",
            "mse": "neg_mean_squared_error",
            "r2": "r2",
        }

        results: List[Dict[str, Any]] = []

        for method_id in methods:
            model = self._get_model_instance(method_id)
            if model is None:
                continue

            spec = ModelRegistry.get_spec(method_id)
            method_name = spec.name if spec else self._pretty_name(method_id)

            try:
                pipe = self._pipeline(X, model, method_id)
                ci95 = None

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")

                    if use_cv:
                        scores = cross_validate(
                            pipe,
                            X,
                            y,
                            cv=splitter,
                            groups=cv_groups,
                            scoring=scoring,
                            n_jobs=self.n_jobs,
                            error_score="raise",
                        )

                        mae_values = -scores["test_mae"]
                        mse_values = -scores["test_mse"]
                        r2_values = scores["test_r2"]

                        metrics = {
                            "mae": round(float(np.mean(mae_values)), 4),
                            "rmse": round(float(np.sqrt(np.mean(mse_values))), 4),
                            "r2_score": round(float(np.mean(r2_values)), 4),
                        }
                        stability_values = r2_values
                        ci95 = self._ci95(r2_values)
                        cv_std = round(float(np.std(stability_values)), 4)
                        cv_mean = metrics["r2_score"]
                    else:
                        X_train, X_test, y_train, y_test, _, _ = self._holdout_split(
                            X, y, "regression", mode, groups, None,
                        )
                        pipe.fit(X_train, y_train)
                        predictions = pipe.predict(X_test)
                        mse = mean_squared_error(y_test, predictions)
                        metrics = {
                            "mae": round(float(mean_absolute_error(y_test, predictions)), 4),
                            "rmse": round(float(np.sqrt(mse)), 4),
                            "r2_score": round(float(r2_score(y_test, predictions)), 4),
                        }
                        cv_std = 0.0
                        cv_mean = metrics["r2_score"]

                results.append({
                    "method_id": method_id,
                    "method": method_name,
                    "status": "EVALUATED",
                    "metrics": metrics,
                    "validation": validation_name if use_cv else "holdout",
                    "folds": folds if use_cv else 1,
                    "stability": cv_std,
                    "cv_mean": cv_mean,
                    "cv_std": cv_std,
                    "cv_ci95": ci95,
                    "beats_baseline": (
                        bool(metrics["rmse"] < baseline["metrics"]["rmse"])
                        if baseline else None
                    ),
                })

            except Exception as exc:
                results.append({
                    "method_id": method_id,
                    "method": method_name,
                    "status": "FAILED",
                    "metrics": {},
                    "error": str(exc),
                })

        evaluated = [r for r in results if r.get("status") == "EVALUATED"]
        evaluated.sort(
            key=lambda r: (r["metrics"]["r2_score"], -r["metrics"]["rmse"]),
            reverse=True,
        )

        failed = [
            {"method_id": r.get("method_id"), "error": r.get("error", "Unknown error")}
            for r in results
            if r.get("status") == "FAILED"
        ]

        return {
            "status": "EVALUATION" if evaluated else "FAILED",
            "task": "regression",
            "target": str(y.name),
            "dataset": {"rows": len(X), "features": X.shape[1]},
            "validation": validation_name if use_cv else "holdout",
            "folds": folds if use_cv else 1,
            "metrics_used": ["mae", "rmse", "r2_score"],
            "ranking_metric": "r2_score",
            "baseline": baseline,
            "results": evaluated,
            "failed_methods": failed,
            "result_count": len(evaluated),
            "message": (
                "Model benar-benar dilatih dan dibandingkan menggunakan "
                f"{self._validation_label(validation_name) if use_cv else 'holdout evaluation'}."
                f"{data_note}"
            ),
        }

    # =========================================================
    # CLUSTERING (Unsupervised)
    # =========================================================

    def _evaluate_clustering(
        self,
        X: pd.DataFrame,
        methods: List[str],
    ) -> Dict[str, Any]:
        preprocessor = self._build_preprocessor(X, requires_scaling=True)

        try:
            X_trans = preprocessor.fit_transform(X)
            if hasattr(X_trans, "toarray"):
                X_trans = X_trans.toarray()
        except Exception as exc:
            return self._error(f"Gagal melakukan preprocessing data clustering: {exc}")

        results: List[Dict[str, Any]] = []

        for method_id in methods:
            model = self._get_model_instance(method_id)
            if model is None:
                continue

            spec = ModelRegistry.get_spec(method_id)
            method_name = spec.name if spec else self._pretty_name(method_id)

            dbscan_eps = None
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")

                    if method_id == "dbscan":
                        labels, dbscan_eps = self._tune_dbscan(model, X_trans)
                    elif hasattr(model, "fit_predict"):
                        labels = model.fit_predict(X_trans)
                    elif hasattr(model, "predict"):
                        model.fit(X_trans)
                        labels = model.predict(X_trans)
                    else:
                        model.fit(X_trans)
                        labels = getattr(model, "labels_", None)

                if labels is None:
                    continue

                labels = np.asarray(labels)
                if len(labels) != len(X_trans):
                    raise ValueError("Jumlah label cluster tidak sama dengan jumlah baris data.")
                # DBSCAN uses -1 for noise. Noise is not a cluster and must not
                # be passed as one to internal validation metrics.
                valid_mask = labels != -1
                clustered_labels = labels[valid_mask]
                clustered_rows = X_trans[valid_mask]
                n_clusters = len(np.unique(clustered_labels))
                noise_count = int((~valid_mask).sum())

                if not (2 <= n_clusters < len(clustered_rows)):
                    results.append({
                        "method_id": method_id,
                        "method": method_name,
                        "status": "NOT_EVALUABLE",
                        "metrics": {
                            "n_clusters": n_clusters,
                            "noise_count": noise_count,
                            "evaluated_rows": len(clustered_rows),
                        },
                        "error": "Metrik internal membutuhkan sedikitnya 2 cluster dan lebih banyak baris daripada cluster setelah noise dikeluarkan.",
                    })
                    continue

                sil = float(silhouette_score(clustered_rows, clustered_labels))
                ch = float(calinski_harabasz_score(clustered_rows, clustered_labels))
                db = float(davies_bouldin_score(clustered_rows, clustered_labels))
                if not np.isfinite([sil, ch, db]).all():
                    raise ValueError("Metrik clustering menghasilkan nilai non-finite.")

                results.append({
                    "method_id": method_id,
                    "method": method_name,
                    "status": "EVALUATED",
                    "metrics": {
                        "n_clusters": n_clusters,
                        "noise_count": noise_count,
                        "evaluated_rows": len(clustered_rows),
                        "silhouette_score": round(sil, 4),
                        "calinski_harabasz": round(ch, 2),
                        "davies_bouldin": round(db, 4),
                    },
                    "validation": "internal_cluster_validation",
                    "folds": 1,
                    "stability": None,
                    "cv_mean": None,
                    "cv_std": None,
                    **({"parameters": {"eps": round(float(dbscan_eps), 4)}} if method_id == "dbscan" and dbscan_eps else {}),
                })

            except Exception as exc:
                results.append({
                    "method_id": method_id,
                    "method": method_name,
                    "status": "FAILED",
                    "metrics": {},
                    "error": str(exc),
                })

        evaluated = [r for r in results if r.get("status") == "EVALUATED"]
        evaluated.sort(
            key=lambda r: r["metrics"]["silhouette_score"],
            reverse=True,
        )

        failed = [
            {"method_id": r.get("method_id"), "error": r.get("error", "Unknown error")}
            for r in results
            if r.get("status") != "EVALUATED"
        ]

        return {
            "status": "EVALUATION" if evaluated else "FAILED",
            "task": "clustering",
            "target": None,
            "dataset": {"rows": len(X), "features": X.shape[1]},
            "validation": "internal_cluster_validation",
            "folds": 1,
            "metrics_used": ["silhouette_score", "calinski_harabasz", "davies_bouldin"],
            "ranking_metric": "silhouette_score",
            "results": evaluated,
            "failed_methods": failed,
            "result_count": len(evaluated),
            "message": "Metrik clustering dihitung pada baris yang memiliki label cluster; noise dikeluarkan. Metode tanpa sedikitnya dua cluster tidak dirangking.",
        }

    # =========================================================
    # ANOMALY DETECTION (Unsupervised)
    # =========================================================

    def _evaluate_anomaly_detection(
        self,
        X: pd.DataFrame,
        methods: List[str],
    ) -> Dict[str, Any]:
        preprocessor = self._build_preprocessor(X, requires_scaling=True)

        try:
            X_trans = preprocessor.fit_transform(X)
            if hasattr(X_trans, "toarray"):
                X_trans = X_trans.toarray()
        except Exception as exc:
            return self._error(f"Gagal melakukan preprocessing data anomali: {exc}")

        results: List[Dict[str, Any]] = []

        for method_id in methods:
            model = self._get_model_instance(method_id)
            if model is None:
                continue

            spec = ModelRegistry.get_spec(method_id)
            method_name = spec.name if spec else self._pretty_name(method_id)

            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")

                    if hasattr(model, "fit_predict"):
                        preds = model.fit_predict(X_trans)
                    else:
                        model.fit(X_trans)
                        preds = model.predict(X_trans)

                n_anomalies = int(np.sum(preds == -1))
                n_total = len(X_trans)
                anomaly_ratio = round(float(n_anomalies / max(n_total, 1)) * 100.0, 2)

                score_spread = 0.0
                if hasattr(model, "decision_function"):
                    try:
                        scores = model.decision_function(X_trans)
                        score_spread = round(float(np.std(scores)), 4)
                    except Exception:
                        pass
                elif hasattr(model, "score_samples"):
                    try:
                        scores = model.score_samples(X_trans)
                        score_spread = round(float(np.std(scores)), 4)
                    except Exception:
                        pass

                results.append({
                    "method_id": method_id,
                    "method": method_name,
                    "status": "EVALUATED",
                    "metrics": {
                        "anomalies_detected": n_anomalies,
                        "anomaly_ratio": anomaly_ratio,
                        "score_spread": score_spread,
                        "inliers_detected": int(np.sum(preds == 1)),
                    },
                    "validation": "outlier_separation_analysis",
                    "folds": 1,
                    "stability": score_spread,
                    "cv_mean": anomaly_ratio,
                    "cv_std": 0.0,
                })

            except Exception as exc:
                results.append({
                    "method_id": method_id,
                    "method": method_name,
                    "status": "FAILED",
                    "metrics": {},
                    "error": str(exc),
                })

        evaluated = [r for r in results if r.get("status") == "EVALUATED"]
        evaluated.sort(
            key=lambda r: (r["metrics"]["score_spread"], -abs(r["metrics"]["anomaly_ratio"] - 5.0)),
            reverse=True,
        )

        failed = [
            {"method_id": r.get("method_id"), "error": r.get("error", "Unknown error")}
            for r in results
            if r.get("status") == "FAILED"
        ]

        return {
            "status": "EVALUATION" if evaluated else "FAILED",
            "task": "anomaly_detection",
            "target": None,
            "dataset": {"rows": len(X), "features": X.shape[1]},
            "validation": "outlier_separation_analysis",
            "folds": 1,
            "metrics_used": ["anomalies_detected", "anomaly_ratio", "score_spread"],
            "ranking_metric": "score_spread",
            "results": evaluated,
            "failed_methods": failed,
            "result_count": len(evaluated),
            "message": "Model anomaly detection dilatih untuk memisahkan data reguler dan outlier aktual.",
        }

    # =========================================================
    # PREPROCESSING & PIPELINE (Leakage-Safe)
    # =========================================================

    def _pipeline(self, X: pd.DataFrame, model, method_id: str) -> Pipeline:
        spec = ModelRegistry.get_spec(method_id)
        requires_scaling = spec.requires_scaling if spec else False
        preprocessor = self._build_preprocessor(
            X, requires_scaling=requires_scaling, method_id=method_id, dynamic_columns=True
        )

        return Pipeline([
            ("feature_preparation", _FoldFeaturePreparation()),
            ("preprocessor", preprocessor),
            ("model", self._maybe_tune(model, method_id)),
        ])

    def _maybe_tune(self, model, method_id: str):
        ctx = self._tune_ctx
        grid = TUNING_GRIDS.get(method_id)
        if not ctx or not grid or model is None:
            return model
        if ctx["mode"] == "time":
            inner = TimeSeriesSplit(n_splits=3)
        elif ctx["classification"]:
            inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.random_state)
        else:
            inner = KFold(n_splits=3, shuffle=True, random_state=self.random_state)
        size = 1
        for values in grid.values():
            size *= len(values)
        return RandomizedSearchCV(
            model, grid, n_iter=min(self.tune_iterations, size), cv=inner,
            scoring="f1_weighted" if ctx["classification"] else "r2",
            random_state=self.random_state, n_jobs=self.n_jobs, error_score="raise",
        )

    def _build_preprocessor(
        self,
        X: pd.DataFrame,
        requires_scaling: bool = False,
        method_id: str = "",
        dynamic_columns: bool = False,
    ) -> ColumnTransformer:
        numeric = _numeric_feature_columns if dynamic_columns else _numeric_feature_columns(X)
        categorical = _categorical_feature_columns if dynamic_columns else _categorical_feature_columns(X)

        transformers = []

        if dynamic_columns or numeric:
            num_steps = [("imputer", SimpleImputer(strategy="median"))]
            if requires_scaling or not method_id.startswith(("random_forest", "extra_trees", "decision_tree")):
                num_steps.append(("scaler", StandardScaler()))
            transformers.append(("numeric", Pipeline(num_steps), numeric))

        if dynamic_columns or categorical:
            if str(method_id).startswith("gradient_boosting") or str(method_id).startswith("hist_gradient"):
                encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            else:
                encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

            cat_steps = [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", encoder),
            ]
            transformers.append(("categorical", Pipeline(cat_steps), categorical))

        return ColumnTransformer(transformers=transformers, remainder="drop")

    @staticmethod
    def _prepare_features(X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()

        # Date parsing
        for col in list(X.columns):
            if MLEvaluator._looks_datetime(X[col]):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    parsed = pd.to_datetime(X[col], errors="coerce")
                    if parsed.notna().mean() >= 0.8:
                        X[f"{col}_year"] = parsed.dt.year
                        X[f"{col}_month"] = parsed.dt.month
                        X[f"{col}_day"] = parsed.dt.day
                        X = X.drop(columns=[col])

        # Drop identifiers and degenerate columns
        drop_columns = []
        for col in X.columns:
            series = X[col]
            normalized = str(col).strip().lower().replace("_", "").replace("-", "").replace(" ", "")

            if normalized in {"id", "identifier", "uuid", "index", "recordid", "passengerid", "rowid"}:
                drop_columns.append(col)
                continue

            if series.nunique(dropna=True) <= 1:
                drop_columns.append(col)
                continue

            # Free text with very high cardinality
            if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
                sample = series.dropna().astype(str).head(500)
                if not sample.empty:
                    avg_len = float(sample.str.len().mean())
                    unique_ratio = float(sample.nunique() / max(len(sample), 1))
                    if avg_len > 60 and unique_ratio > 0.5:
                        drop_columns.append(col)

        return X.drop(columns=drop_columns, errors="ignore")

    @staticmethod
    def _looks_datetime(series: pd.Series) -> bool:
        if pd.api.types.is_datetime64_any_dtype(series):
            return True
        if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            return False
        sample = series.dropna().head(50)
        if sample.empty:
            return False
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(sample, errors="coerce")
        return float(parsed.notna().mean()) >= 0.8

    # =========================================================
    # FEATURE IMPORTANCE AND MODEL EXPORT
    # =========================================================

    @staticmethod
    def _jsonable(params):
        if not params:
            return None
        out = {}
        for key, value in params.items():
            out[str(key)] = value.item() if hasattr(value, "item") else value
        return out

    def _permutation_importance(self, pipe, X_test, y_test, classification, top=20):
        """Score drop when a raw column is shuffled, on the untouched test set.

        This measures what the fitted model relies on, not causal effect, and
        correlated columns can share or hide importance.
        """
        if X_test.shape[1] > 150 or len(X_test) < 5:
            return []
        try:
            if len(X_test) > 2000:
                idx = np.random.RandomState(self.random_state).choice(len(X_test), 2000, replace=False)
                X_test, y_test = X_test.iloc[idx], y_test.iloc[idx]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = permutation_importance(
                    pipe, X_test, y_test,
                    scoring="f1_weighted" if classification else "r2",
                    n_repeats=5, random_state=self.random_state, n_jobs=1,
                )
        except Exception:
            return []
        order = np.argsort(result.importances_mean)[::-1][:top]
        return [
            {
                "feature": str(X_test.columns[i]),
                "importance": round(float(result.importances_mean[i]), 5),
                "std": round(float(result.importances_std[i]), 5),
            }
            for i in order
        ]

    def export_model(
        self,
        dataframe: pd.DataFrame,
        target: str,
        task: str,
        method_id: str,
        path: str,
        group_column: Optional[str] = None,
        time_column: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Fit one model on all rows and save it with its metadata (joblib).

        The file is a pickle: only load files you created yourself or trust.
        Metrics for this model come from ``evaluate``; the exported fit uses
        every row, so it has no held-out score of its own.
        """
        import platform
        import sys

        import joblib
        import sklearn

        if task not in {"binary_classification", "multiclass_classification", "regression"}:
            raise ValueError("Ekspor model hanya untuk klasifikasi dan regresi.")
        if target not in dataframe.columns:
            raise ValueError(f"Target '{target}' tidak ditemukan.")
        data = dataframe.dropna(subset=[target]).reset_index(drop=True)
        drop = [c for c in (group_column, time_column) if c and c in data.columns]
        X = data.drop(columns=[target] + drop)
        y = data[target]
        copies = [c for c in X.columns if X[c].equals(y)]
        X = X.drop(columns=copies)
        if task == "regression":
            finite = np.isfinite(pd.to_numeric(y, errors="coerce").to_numpy(dtype=float))
            X, y = X.loc[finite].reset_index(drop=True), y.loc[finite].reset_index(drop=True)
        if X.shape[1] == 0 or len(X) < 10:
            raise ValueError("Data tidak cukup untuk melatih model.")
        model = self._get_model_instance(method_id)
        if model is None:
            raise ValueError(f"Model '{method_id}' tidak tersedia.")
        self._tune_ctx = (
            {"classification": task != "regression", "mode": "time" if time_column else "random"}
            if self.tune else None
        )
        try:
            pipe = self._pipeline(X, model, method_id)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipe.fit(X, y)
        finally:
            self._tune_ctx = None
        step = pipe.named_steps["model"]
        metadata = {
            "method_id": method_id,
            "task": task,
            "target": str(target),
            "features": [str(c) for c in X.columns],
            "excluded_target_copies": [str(c) for c in copies],
            "rows_trained": int(len(X)),
            "best_params": self._jsonable(getattr(step, "best_params_", None)),
            "random_state": self.random_state,
            "created": pd.Timestamp.now(tz="UTC").isoformat(),
            "versions": {
                "python": sys.version.split()[0],
                "scikit-learn": sklearn.__version__,
                "pandas": pd.__version__,
                "numpy": np.__version__,
                "platform": platform.platform(),
            },
            "note": "Dilatih pada seluruh baris; tidak ada skor uji sendiri. File joblib/pickle: muat hanya dari sumber tepercaya.",
        }
        joblib.dump({"pipeline": pipe, "metadata": metadata}, path)
        return metadata

    @staticmethod
    def load_exported_model(path: str):
        """Return (pipeline, metadata). Trusted files only (pickle)."""
        import joblib

        bundle = joblib.load(path)
        return bundle["pipeline"], bundle["metadata"]

    # =========================================================
    # DBSCAN PARAMETER SELECTION
    # =========================================================

    def _tune_dbscan(self, model, X_trans):
        """Choose eps from the data instead of a fixed 0.5.

        Candidates are quantiles of each row's distance to its k-th neighbour
        (k = min_samples). The candidate with at least two clusters, at most
        half the rows as noise and the best silhouette wins. If none
        qualifies, the registry default is kept and the result is reported as
        not evaluable rather than forced.
        """
        from sklearn.cluster import DBSCAN
        from sklearn.neighbors import NearestNeighbors

        min_samples = int(getattr(model, "min_samples", 5))
        n = len(X_trans)
        if n <= min_samples + 1:
            return model.fit_predict(X_trans), None
        sample = X_trans
        if n > 5000:
            idx = np.random.RandomState(self.random_state).choice(n, 5000, replace=False)
            sample = X_trans[idx]
        k = min(min_samples, len(sample) - 1)
        distances = NearestNeighbors(n_neighbors=k + 1).fit(sample).kneighbors(sample)[0][:, -1]
        candidates = sorted({float(np.quantile(distances, q)) for q in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)})
        best = None
        for eps in candidates:
            if eps <= 0:
                continue
            labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X_trans)
            mask = labels != -1
            clusters = len(np.unique(labels[mask]))
            if clusters < 2 or mask.sum() <= clusters or (~mask).mean() > 0.5:
                continue
            try:
                score = float(silhouette_score(X_trans[mask], labels[mask]))
            except ValueError:
                continue
            if best is None or score > best[0]:
                best = (score, eps, labels)
        if best is None:
            return model.fit_predict(X_trans), float(model.eps)
        return best[2], best[1]

    # =========================================================
    # BASELINE AND UNCERTAINTY
    # =========================================================

    def _baseline(self, X, y, splitter, groups, classification):
        """Score a no-information model with the same folds as the candidates.

        A candidate that does not beat this has learned nothing useful.
        """
        placeholder = np.zeros((len(y), 1))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if classification:
                    scores = cross_validate(
                        DummyClassifier(strategy="most_frequent"), placeholder, y,
                        cv=splitter, groups=groups,
                        scoring={"accuracy": "accuracy", "f1": "f1_weighted"},
                    )
                    return {
                        "method": "Majority class (baseline)",
                        "metrics": {
                            "accuracy": self._mean_pct(scores["test_accuracy"]),
                            "f1_score": self._mean_pct(scores["test_f1"]),
                        },
                    }
                scores = cross_validate(
                    DummyRegressor(strategy="mean"), placeholder, y,
                    cv=splitter, groups=groups,
                    scoring={"mse": "neg_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"},
                )
                return {
                    "method": "Mean predictor (baseline)",
                    "metrics": {
                        "mae": round(float(np.mean(-scores["test_mae"])), 4),
                        "rmse": round(float(np.sqrt(np.mean(-scores["test_mse"]))), 4),
                        "r2_score": round(float(np.mean(scores["test_r2"])), 4),
                    },
                }
        except Exception:
            return None

    @staticmethod
    def _ci95(values):
        """Approximate 95% t-interval over fold scores.

        Folds share training data, so the true uncertainty is larger than this
        interval suggests; treat it as a lower bound on the spread.
        """
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if len(values) < 2:
            return None
        from scipy import stats as _stats
        mean = float(values.mean())
        margin = float(
            _stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
        )
        return [round(mean - margin, 4), round(mean + margin, 4)]

    # =========================================================
    # SPLIT STRATEGIES (random / group / time)
    # =========================================================

    _VALIDATION_LABELS = {
        "stratified_k_fold": "Stratified K-Fold Cross Validation",
        "k_fold": "K-Fold Cross Validation",
        "stratified_group_k_fold": "Stratified Group K-Fold Cross Validation",
        "group_k_fold": "Group K-Fold Cross Validation",
        "time_series_split": "Time Series Split (urutan waktu dipertahankan)",
    }

    def _validation_label(self, name: str) -> str:
        return self._VALIDATION_LABELS.get(name, name)

    @staticmethod
    def _time_order(series: pd.Series):
        """Row labels in chronological order, or None if unreadable."""
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            values = pd.to_numeric(series, errors="coerce")
        else:
            values = pd.to_datetime(series, errors="coerce")
        valid = values.notna()
        if valid.sum() < max(10, int(len(series) * 0.8)):
            return None
        return values[valid].sort_values(kind="stable").index

    def _sample_group_rows(self, groups: pd.Series, limit: int) -> np.ndarray:
        """Pick whole groups at random until about `limit` rows are covered."""
        rng = np.random.RandomState(self.random_state)
        sizes = groups.value_counts()
        chosen, total = [], 0
        for name in rng.permutation(sizes.index.to_numpy()):
            if total >= limit:
                break
            chosen.append(name)
            total += int(sizes[name])
        return np.flatnonzero(groups.isin(chosen).to_numpy())

    def _cv_plan(self, mode, y, groups, classification, max_folds):
        """Return (splitter, folds, use_cv, validation_name)."""
        if mode == "group":
            folds = min(self.cv, int(groups.nunique()), max_folds)
            if folds < 2:
                return None, 1, False, "holdout"
            if classification:
                return (
                    StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=self.random_state),
                    folds, True, "stratified_group_k_fold",
                )
            return GroupKFold(n_splits=folds), folds, True, "group_k_fold"
        if mode == "time":
            folds = min(self.cv, max_folds - 1, len(y) // 2 - 1)
            if folds < 2:
                return None, 1, False, "holdout"
            return TimeSeriesSplit(n_splits=folds), folds, True, "time_series_split"
        folds = min(self.cv, max_folds)
        if folds < 2:
            return None, 1, False, "holdout"
        if classification:
            return (
                StratifiedKFold(n_splits=folds, shuffle=True, random_state=self.random_state),
                folds, True, "stratified_k_fold",
            )
        return (
            KFold(n_splits=folds, shuffle=True, random_state=self.random_state),
            folds, True, "k_fold",
        )

    def _holdout_split(self, X, y, task, mode, groups, times, stratify=None):
        """Split off an untouched test set that respects the chosen mode.

        Returns X_train, X_test, y_train, y_test, groups_train, detail.
        """
        classification = task != "regression"
        if stratify is None:
            stratify = classification
        if mode == "group":
            splitter = GroupShuffleSplit(
                n_splits=1, test_size=self.test_size, random_state=self.random_state,
            )
            train_idx, test_idx = next(splitter.split(X, y, groups=groups))
            overlap = set(groups.iloc[train_idx]) & set(groups.iloc[test_idx])
            detail = {"group_overlap": len(overlap)}
            groups_train = groups.iloc[train_idx].reset_index(drop=True)
        elif mode == "time":
            holdout = max(1, int(np.ceil(len(X) * self.test_size)))
            cut = len(X) - holdout
            train_idx, test_idx = np.arange(cut), np.arange(cut, len(X))
            detail = {}
            if times is not None:
                detail = {
                    "train_until": str(times.iloc[cut - 1]),
                    "test_from": str(times.iloc[cut]),
                }
            groups_train = None
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=self.test_size, random_state=self.random_state,
                stratify=y if (classification and stratify) else None,
            )
            return X_train, X_test, y_train, y_test, None, {}

        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        if classification and y_train.nunique() < 2:
            raise ValueError("data latih hanya memuat satu kelas")
        return (
            X_train.reset_index(drop=True), X_test.reset_index(drop=True),
            y_train.reset_index(drop=True), y_test.reset_index(drop=True),
            groups_train, detail,
        )

    # =========================================================
    # TARGET LEAKAGE WARNINGS
    # =========================================================

    def _leakage_warnings(self, X: pd.DataFrame, y: pd.Series, task: str) -> List[Dict[str, Any]]:
        """Flag columns that look like a restatement of the target.

        Warning only: a strong legitimate predictor can trip these, so the
        columns are reported, never removed.
        """
        found: List[Dict[str, Any]] = []
        if len(X) < 20:
            return found
        if len(X) > 20_000:
            idx = np.random.RandomState(self.random_state).choice(len(X), 20_000, replace=False)
            X, y = X.iloc[idx], y.iloc[idx]
        regression = task == "regression"
        y_num = pd.to_numeric(y, errors="coerce") if regression else None

        for column in list(X.columns)[:200]:
            col = X[column]
            try:
                if pd.api.types.is_bool_dtype(col):
                    col = col.astype(int)
                if pd.api.types.is_numeric_dtype(col):
                    if col.nunique(dropna=True) < 2:
                        continue
                    if regression:
                        pair = pd.DataFrame({"a": col.values, "b": y_num.values})
                        pair = pair.replace([np.inf, -np.inf], np.nan).dropna()
                        if len(pair) < 20:
                            continue
                        rho = abs(pair["a"].rank().corr(pair["b"].rank()))
                        pearson = abs(pair["a"].corr(pair["b"]))
                        score = max(0.0 if rho != rho else rho, 0.0 if pearson != pearson else pearson)
                        if score >= 0.995:
                            found.append({
                                "column": str(column), "kind": "near_copy_of_target",
                                "score": round(float(score), 4),
                                "reason": f"Korelasi dengan target {score:.3f}; kolom hampir menyalin target.",
                            })
                    else:
                        pair = pd.DataFrame({"a": col.values, "b": y.values})
                        pair = pair.replace([np.inf, -np.inf], np.nan).dropna()
                        if len(pair) < 20:
                            continue
                        ranges = pair.groupby("b")["a"].agg(["min", "max"]).sort_values("min")
                        mins = ranges["min"].to_numpy()[1:]
                        maxs = ranges["max"].to_numpy()[:-1]
                        if len(ranges) >= 2 and (mins > maxs).all():
                            found.append({
                                "column": str(column), "kind": "perfect_separator",
                                "score": 1.0,
                                "reason": "Rentang nilai tiap kelas tidak tumpang tindih; kolom memisahkan kelas dengan sempurna.",
                            })
                elif not regression:
                    pair = pd.DataFrame({"a": col.astype(str).values, "b": y.values})
                    levels = pair["a"].nunique()
                    if 2 <= levels <= len(pair) * 0.5 and (pair.groupby("a")["b"].nunique() == 1).all():
                        found.append({
                            "column": str(column), "kind": "determines_target",
                            "score": 1.0,
                            "reason": "Setiap nilai kolom hanya muncul dengan satu nilai target.",
                        })
            except Exception:
                continue
        flagged = {w["column"] for w in found}
        found.extend(self._single_feature_leakage(X, y, regression, flagged))
        return found

    def _single_feature_leakage(self, X, y, regression, already):
        """Flag columns that alone predict the target almost perfectly.

        A depth-limited tree is cross-validated on each column separately, so
        non-linear and non-monotonic restatements of the target (for example a
        square or a bucketed copy) are caught where correlation is blind.
        Strong but legitimate predictors can trigger this; it only warns.
        """
        from sklearn.model_selection import cross_val_score
        from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

        out = []
        if len(X) > 5000:
            idx = np.random.RandomState(self.random_state).choice(len(X), 5000, replace=False)
            X, y = X.iloc[idx], y.iloc[idx]
        y_arr = pd.to_numeric(y, errors="coerce").to_numpy(dtype=float) if regression else pd.factorize(y.astype(str))[0]
        if not regression and len(np.unique(y_arr)) < 2:
            return out
        folds = 5 if regression else min(5, int(pd.Series(y_arr).value_counts().min()))
        if folds < 2:
            return out
        for column in list(X.columns)[:60]:
            if str(column) in already:
                continue
            col = X[column]
            try:
                if pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col):
                    values = pd.to_numeric(col, errors="coerce").replace([np.inf, -np.inf], np.nan)
                    if values.nunique(dropna=True) < 2:
                        continue
                    values = values.fillna(values.median())
                else:
                    codes = pd.factorize(col.astype(str))[0]
                    if len(np.unique(codes)) < 2 or len(np.unique(codes)) > len(col) * 0.5:
                        continue
                    values = pd.Series(codes, index=col.index)
                mask = np.isfinite(y_arr)
                feature = values.to_numpy(dtype=float)[mask].reshape(-1, 1)
                target = y_arr[mask]
                if len(target) < 30:
                    continue
                if regression:
                    model = DecisionTreeRegressor(max_depth=8, min_samples_leaf=3, random_state=self.random_state)
                    score = float(np.mean(cross_val_score(model, feature, target, cv=folds, scoring="r2")))
                    hit = score >= 0.93  # trees are step functions: smooth maps score a bit under 1
                else:
                    model = DecisionTreeClassifier(max_depth=8, min_samples_leaf=3, random_state=self.random_state)
                    score = float(np.mean(cross_val_score(model, feature, target, cv=folds, scoring="accuracy")))
                    majority = float(pd.Series(target).value_counts(normalize=True).iloc[0])
                    hit = score >= 0.98 and score > majority + 0.05
                if hit:
                    out.append({
                        "column": str(column), "kind": "single_feature_near_perfect",
                        "score": round(score, 4),
                        "reason": (
                            f"Kolom ini sendirian memprediksi target hampir sempurna (CV {score:.3f}); "
                            "periksa apakah nilainya baru diketahui setelah target terjadi."
                        ),
                    })
            except Exception:
                continue
        return out

    # =========================================================
    # SAMPLING
    # =========================================================

    def _stratified_sample(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        n: int,
    ) -> tuple[pd.DataFrame, pd.Series]:
        if len(X) <= n:
            return X, y

        selected_parts = []
        for _, indices in y.groupby(y).groups.items():
            count = max(1, int(round(n * len(indices) / len(y))))
            count = min(count, len(indices))
            selected_parts.append(
                pd.Series(indices).sample(count, random_state=self.random_state).to_numpy()
            )

        selected = np.concatenate(selected_parts)
        if len(selected) > n:
            selected = pd.Series(selected).sample(n, random_state=self.random_state).to_numpy()

        return X.loc[selected], y.loc[selected]

    # =========================================================
    # MODEL FACTORY HELPER
    # =========================================================

    def _get_model_instance(self, method_id: str):
        return ModelRegistry.instantiate(method_id, random_state=self.random_state)

    # Legacy compatibility methods
    def _classification_model(self, method_id: str):
        return self._get_model_instance(method_id)

    def _regression_model(self, method_id: str):
        return self._get_model_instance(method_id)

    # =========================================================
    # METRICS & HELPERS
    # =========================================================

    @staticmethod
    def _mean_pct(values) -> float:
        return round(float(np.mean(values) * 100.0), 2)

    @staticmethod
    def _classification_metrics(y_true, predictions) -> Dict[str, float]:
        return {
            "accuracy": round(float(accuracy_score(y_true, predictions) * 100.0), 2),
            "precision": round(
                float(precision_score(y_true, predictions, average="weighted", zero_division=0) * 100.0),
                2,
            ),
            "recall": round(
                float(recall_score(y_true, predictions, average="weighted", zero_division=0) * 100.0),
                2,
            ),
            "f1_score": round(
                float(f1_score(y_true, predictions, average="weighted", zero_division=0) * 100.0),
                2,
            ),
        }

    @staticmethod
    def _pretty_name(method_id: str) -> str:
        return str(method_id).replace("_", " ").title()

    @staticmethod
    def _error(message: str) -> Dict[str, Any]:
        return {
            "status": "ERROR",
            "results": [],
            "failed_methods": [],
            "result_count": 0,
            "message": message,
        }
