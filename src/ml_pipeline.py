"""
ml_pipeline.py
==============
Core Machine Learning engine for AutoML Studio.

This module defines the AutoMLPipeline class, which is responsible for:
    1. Preprocessing raw tabular data (missing values, encoding, scaling, splitting).
    2. Training multiple classification algorithms.
    3. Evaluating each model with standard classification metrics.
    4. Selecting the best-performing model.
    5. Persisting the best model together with its preprocessing artifacts
       (scaler, label encoders, feature names) so it can be reloaded and
       used for inference on new, unseen data.

This class is consumed directly by app.py (the Streamlit front-end) and by
visualization.py (which plots the metrics produced here). The public method
signatures defined in this file are considered a stable contract for the
rest of the project.

Author: AutoML Studio
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Module-level logger. app.py can configure handlers/levels; this module
# only emits log records, it never configures global logging state.
logger = logging.getLogger(__name__)


class AutoMLPipeline:
    """
    End-to-end classification pipeline: preprocessing, multi-model training,
    evaluation, best-model selection, and model persistence.

    Attributes:
        test_size (float): Fraction of data reserved for the test split.
        random_state (int): Seed used everywhere for full reproducibility.
        feature_names (Optional[List[str]]): Column names of the feature
            matrix, captured during preprocess_data().
        target_column (Optional[str]): Name of the column used as the label.
        label_encoders (Dict[str, LabelEncoder]): One fitted LabelEncoder per
            categorical feature column, keyed by column name.
        target_encoder (Optional[LabelEncoder]): Fitted encoder for the
            target column, if the target was categorical. None if the
            target was already numeric.
        scaler (Optional[StandardScaler]): Fitted scaler used on all
            features after encoding.
        numeric_fill_values (Dict[str, float]): Median used to impute each
            numeric column, stored for consistent inference later.
        categorical_fill_values (Dict[str, Any]): Mode used to impute each
            categorical column, stored for consistent inference later.
    """

    # Names of algorithms in a fixed, user-facing order. Kept as a class
    # constant so visualization.py and app.py can rely on consistent
    # ordering without re-deriving it from a dict.
    MODEL_NAMES: Tuple[str, ...] = (
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "KNN",
        "Naive Bayes",
        "SVM",
    )

    def __init__(self, test_size: float = 0.2, random_state: int = 42) -> None:
        """
        Initialize the pipeline configuration.

        Args:
            test_size: Proportion of the dataset to include in the test
                split (between 0 and 1).
            random_state: Seed for all stochastic operations, ensuring the
                same results across runs.

        Raises:
            ValueError: If test_size is not strictly between 0 and 1.
        """
        if not 0.0 < test_size < 1.0:
            raise ValueError("test_size must be a float between 0 and 1 (exclusive).")

        self.test_size = test_size
        self.random_state = random_state

        # Preprocessing artifacts populated by preprocess_data(). Declared
        # up front so the object's shape is obvious from __init__ alone.
        self.feature_names: Optional[List[str]] = None
        self.target_column: Optional[str] = None
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.target_encoder: Optional[LabelEncoder] = None
        self.scaler: Optional[StandardScaler] = None
        self.numeric_fill_values: Dict[str, float] = {}
        self.categorical_fill_values: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------
    def preprocess_data(
        self, df: pd.DataFrame, target_column: str
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Clean, encode, scale, and split a raw DataFrame into train/test sets.

        Pipeline steps (in order):
            1. Validate the target column exists and split it from features.
            2. Impute missing values (median for numeric, mode for
               categorical columns).
            3. Label-encode every categorical feature column.
            4. Label-encode the target column if it is non-numeric.
            5. Perform a train/test split (stratified when possible).
            6. Fit a StandardScaler on the training features and apply it
               to both splits.

        Args:
            df: The raw input DataFrame, including the target column.
            target_column: Name of the column to be predicted.

        Returns:
            A tuple (X_train, X_test, y_train, y_test) of NumPy arrays,
            ready to be passed directly into train_all_models().

        Raises:
            ValueError: If target_column is not present in df, or if df
                has fewer than 2 rows after basic validation.
        """
        if target_column not in df.columns:
            raise ValueError(
                f"Target column '{target_column}' was not found in the dataset."
            )
        if len(df) < 2:
            raise ValueError("Dataset must contain at least 2 rows to train a model.")

        self.target_column = target_column

        # Work on a copy so the caller's original DataFrame is never mutated.
        data = df.copy()

        # Step 1: separate features and target.
        X = data.drop(columns=[target_column])
        y = data[target_column]

        if X.shape[1] == 0:
            raise ValueError(
                "No feature columns remain after removing the target column."
            )

        self.feature_names = list(X.columns)

        # Step 2: impute missing values, remembering the fill values so
        # the exact same imputation can be replayed on new data at
        # inference time.
        X = self._handle_missing_values(X)

        # Step 3: encode categorical feature columns.
        X = self._encode_features(X)

        # Step 4: encode the target if it is categorical (object/category
        # dtype, or numeric-but-non-numeric-typed strings).
        y = self._encode_target(y)

        # Step 5: train/test split. Stratification keeps class proportions
        # consistent between train and test, but is only valid when every
        # class has at least 2 members (required by scikit-learn) -- we
        # fall back to a plain split otherwise.
        stratify = y if self._can_stratify(y) else None
        X_train, X_test, y_train, y_test = train_test_split(
            X.values,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=stratify,
        )

        # Step 6: scale features. The scaler is fit ONLY on training data
        # to avoid data leakage from the test set.
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        logger.info(
            "Preprocessing complete: %d train rows, %d test rows, %d features.",
            X_train_scaled.shape[0],
            X_test_scaled.shape[0],
            X_train_scaled.shape[1],
        )

        return X_train_scaled, X_test_scaled, y_train, y_test

    def _handle_missing_values(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Impute missing values column by column.

        Numeric columns are filled with their median; categorical/object
        columns are filled with their mode (most frequent value). The
        computed fill values are cached on the instance so identical
        imputation can be applied to new data during inference.

        Args:
            X: Feature DataFrame, possibly containing NaN values.

        Returns:
            A new DataFrame with all missing values imputed.
        """
        X = X.copy()

        for column in X.columns:
            if X[column].isnull().sum() == 0:
                continue

            if pd.api.types.is_numeric_dtype(X[column]):
                fill_value = X[column].median()
                self.numeric_fill_values[column] = fill_value
            else:
                mode_series = X[column].mode(dropna=True)
                fill_value = mode_series.iloc[0] if not mode_series.empty else "missing"
                self.categorical_fill_values[column] = fill_value

            X[column] = X[column].fillna(fill_value)

        return X

    def _encode_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Label-encode every non-numeric feature column.

        Each categorical column gets its own fitted LabelEncoder, stored in
        self.label_encoders keyed by column name, so the exact same mapping
        can be reused on new data.

        Args:
            X: Feature DataFrame after missing-value imputation.

        Returns:
            A new DataFrame where all columns are numeric.
        """
        X = X.copy()

        for column in X.columns:
            if not pd.api.types.is_numeric_dtype(X[column]):
                encoder = LabelEncoder()
                X[column] = encoder.fit_transform(X[column].astype(str))
                self.label_encoders[column] = encoder

        return X

    def _encode_target(self, y: pd.Series) -> np.ndarray:
        """
        Label-encode the target column if it is non-numeric.

        Args:
            y: The raw target Series.

        Returns:
            A NumPy array of integer-encoded (or already-numeric) labels.
        """
        if pd.api.types.is_numeric_dtype(y):
            self.target_encoder = None
            return y.to_numpy()

        self.target_encoder = LabelEncoder()
        return self.target_encoder.fit_transform(y.astype(str))

    @staticmethod
    def _can_stratify(y: np.ndarray) -> bool:
        """
        Determine whether stratified splitting is safe for the given labels.

        Stratification requires every class to have at least 2 members;
        otherwise scikit-learn raises an error.

        Args:
            y: Encoded target array.

        Returns:
            True if stratified splitting can be safely performed.
        """
        _, counts = np.unique(y, return_counts=True)
        return bool(np.all(counts >= 2))

    # ------------------------------------------------------------------
    # Model definitions
    # ------------------------------------------------------------------
    def get_models(self) -> Dict[str, Any]:
        """
        Instantiate all six required classification algorithms.

        A fresh dictionary of unfitted estimators is created on every call,
        so repeated calls (e.g. across multiple datasets in the same
        Streamlit session) never reuse stale fitted state.

        Returns:
            A dictionary mapping model name (matching MODEL_NAMES) to an
            unfitted scikit-learn estimator instance.
        """
        return {
            "Logistic Regression": LogisticRegression(
                max_iter=1000, random_state=self.random_state
            ),
            "Decision Tree": DecisionTreeClassifier(random_state=self.random_state),
            "Random Forest": RandomForestClassifier(
                n_estimators=100, random_state=self.random_state
            ),
            "KNN": KNeighborsClassifier(n_neighbors=5),
            "Naive Bayes": GaussianNB(),
            "SVM": SVC(probability=True, random_state=self.random_state),
        }

    # ------------------------------------------------------------------
    # Training and evaluation
    # ------------------------------------------------------------------
    def train_all_models(
        self,
        X_train: np.ndarray,
        X_test: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Train every model returned by get_models() and evaluate each one.

        Args:
            X_train: Scaled training feature matrix.
            X_test: Scaled test feature matrix.
            y_train: Training labels.
            y_test: Test labels.

        Returns:
            A tuple of:
                - results_df: DataFrame with one row per model and columns
                  ["Model", "Accuracy", "Precision", "Recall", "F1 Score"],
                  sorted by Accuracy descending.
                - trained_models: Dictionary mapping model name to its
                  fitted estimator, so the best one can be retrieved and
                  saved without retraining.
        """
        models = self.get_models()
        trained_models: Dict[str, Any] = {}
        results: List[Dict[str, Any]] = []

        for name, model in models.items():
            logger.info("Training model: %s", name)
            model.fit(X_train, y_train)
            trained_models[name] = model

            metrics = self.evaluate_model(model, X_test, y_test)
            results.append({"Model": name, **metrics})

        results_df = pd.DataFrame(results).sort_values(
            by="Accuracy", ascending=False
        ).reset_index(drop=True)

        return results_df, trained_models

    @staticmethod
    def evaluate_model(model: Any, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """
        Compute standard classification metrics for a single fitted model.

        Precision, Recall, and F1 use weighted averaging so the metrics
        remain well-defined for multi-class targets, and zero_division is
        set to 0 to avoid warnings/crashes on edge cases (e.g. a class with
        no predicted samples).

        Args:
            model: A fitted scikit-learn classifier.
            X_test: Scaled test feature matrix.
            y_test: True test labels.

        Returns:
            A dictionary with keys "Accuracy", "Precision", "Recall",
            "F1 Score", each rounded to 4 decimal places.
        """
        y_pred = model.predict(X_test)

        return {
            "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "Precision": round(
                float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
                4,
            ),
            "Recall": round(
                float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
                4,
            ),
            "F1 Score": round(
                float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4
            ),
        }

    # ------------------------------------------------------------------
    # Best model selection
    # ------------------------------------------------------------------
    @staticmethod
    def get_best_model(
        results_df: pd.DataFrame,
        trained_models: Dict[str, Any],
        metric: str = "Accuracy",
    ) -> Tuple[str, Any, Dict[str, float]]:
        """
        Select the best-performing model according to a chosen metric.

        Args:
            results_df: The metrics DataFrame produced by train_all_models().
            trained_models: The fitted-models dictionary produced by
                train_all_models().
            metric: Which column of results_df to rank by. Must be one of
                "Accuracy", "Precision", "Recall", "F1 Score".

        Returns:
            A tuple of (best_model_name, best_model_instance, best_metrics)
            where best_metrics is that model's full metrics row as a dict.

        Raises:
            ValueError: If metric is not a recognized column, or if
                results_df is empty.
        """
        valid_metrics = {"Accuracy", "Precision", "Recall", "F1 Score"}
        if metric not in valid_metrics:
            raise ValueError(f"metric must be one of {valid_metrics}, got '{metric}'.")
        if results_df.empty:
            raise ValueError("results_df is empty; cannot determine a best model.")

        best_row = results_df.sort_values(by=metric, ascending=False).iloc[0]
        best_name = str(best_row["Model"])
        best_model = trained_models[best_name]
        best_metrics = best_row.to_dict()

        return best_name, best_model, best_metrics

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save_model(self, model: Any, model_name: str, filepath: str) -> None:
        """
        Persist a trained model bundled with all preprocessing artifacts.

        The saved bundle contains everything required to preprocess new,
        raw input data and generate predictions without needing access to
        this AutoMLPipeline instance again.

        Args:
            model: The fitted estimator to save (typically the best model).
            model_name: Human-readable name of the model (e.g. "Random Forest").
            filepath: Destination path for the .pkl file.

        Raises:
            ValueError: If preprocess_data() has not been run yet, since
                the scaler/feature metadata would be missing.
        """
        if self.scaler is None or self.feature_names is None:
            raise ValueError(
                "No preprocessing artifacts found. Call preprocess_data() "
                "before saving a model."
            )

        bundle = {
            "model": model,
            "model_name": model_name,
            "scaler": self.scaler,
            "label_encoders": self.label_encoders,
            "target_encoder": self.target_encoder,
            "feature_names": self.feature_names,
            "target_column": self.target_column,
            "numeric_fill_values": self.numeric_fill_values,
            "categorical_fill_values": self.categorical_fill_values,
        }

        joblib.dump(bundle, filepath)
        logger.info("Model '%s' saved to %s", model_name, filepath)

    @staticmethod
    def load_model(filepath: str) -> Dict[str, Any]:
        """
        Load a previously saved model bundle from disk.

        Args:
            filepath: Path to the .pkl file created by save_model().

        Returns:
            The bundle dictionary containing the model and every
            preprocessing artifact needed to run inference on new data.
        """
        bundle = joblib.load(filepath)
        logger.info("Model bundle loaded from %s", filepath)
        return bundle