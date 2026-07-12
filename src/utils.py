"""
utils.py
========
Data-handling utility functions for AutoML Studio.

This module defines the DataUtils class, a collection of stateless static
methods used by app.py to load CSV files and generate every piece of
exploratory data analysis (EDA) information shown in the UI: shape,
dtypes, missing values, duplicates, and summary statistics.

Keeping these as static methods (no instance state) is intentional: EDA
operations are pure functions of the input DataFrame, so there is no
benefit to instantiating an object, and it keeps app.py's call sites simple
(DataUtils.method(df) rather than needing to manage an object's lifecycle).

Author: AutoML Studio
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

logger = logging.getLogger(__name__)


class DataUtils:
    """
    Stateless collection of dataset loading and inspection utilities.

    All methods are static: they take a DataFrame (or file) as input and
    return plain Python / pandas objects, with no side effects other than
    the explicitly file-system-related ones (load_csv, ensure_directory_exists).
    """

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    @staticmethod
    def load_csv(file: Union[str, Any]) -> pd.DataFrame:
        """
        Load a CSV file into a pandas DataFrame.

        Accepts either a filesystem path (str) or a file-like object such
        as Streamlit's UploadedFile, which behaves like a binary buffer
        and is accepted directly by pandas.read_csv.

        Args:
            file: Path to a CSV file, or a file-like/buffer object.

        Returns:
            The loaded DataFrame.

        Raises:
            ValueError: If the file cannot be parsed as CSV, or if the
                resulting DataFrame is empty (no rows or no columns).
        """
        try:
            df = pd.read_csv(file)
        except Exception as exc:  # pandas can raise several exception types
            raise ValueError(f"Failed to read CSV file: {exc}") from exc

        if df.shape[0] == 0 or df.shape[1] == 0:
            raise ValueError(
                "The uploaded CSV file is empty or could not be parsed "
                "into any rows/columns."
            )

        logger.info("Loaded CSV with shape %s", df.shape)
        return df

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    @staticmethod
    def validate_dataframe(df: pd.DataFrame) -> Tuple[bool, Optional[str]]:
        """
        Run basic sanity checks on a DataFrame before allowing training.

        Args:
            df: The DataFrame to validate.

        Returns:
            A tuple (is_valid, error_message). error_message is None when
            is_valid is True, otherwise it describes the first problem found.
        """
        if df is None or df.empty:
            return False, "The dataset is empty."

        if df.shape[0] < 10:
            return False, (
                f"The dataset only has {df.shape[0]} rows. At least 10 rows "
                "are recommended for a meaningful train/test split."
            )

        if df.shape[1] < 2:
            return False, (
                "The dataset must have at least 2 columns (1 feature + 1 target)."
            )

        fully_null_columns = df.columns[df.isnull().all()].tolist()
        if fully_null_columns:
            return False, (
                f"These columns are entirely empty and must be removed: "
                f"{fully_null_columns}"
            )

        return True, None

    # ------------------------------------------------------------------
    # Basic info
    # ------------------------------------------------------------------
    @staticmethod
    def get_basic_info(df: pd.DataFrame) -> Dict[str, Any]:
        """
        Compute high-level dataset information.

        Args:
            df: The DataFrame to inspect.

        Returns:
            A dictionary with keys: "rows", "columns", "column_names",
            "memory_usage_mb", "duplicate_rows".
        """
        memory_usage_mb = df.memory_usage(deep=True).sum() / (1024 ** 2)

        return {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "column_names": list(df.columns),
            "memory_usage_mb": round(float(memory_usage_mb), 3),
            "duplicate_rows": int(df.duplicated().sum()),
        }

    # ------------------------------------------------------------------
    # Data types
    # ------------------------------------------------------------------
    @staticmethod
    def get_dtypes_summary(df: pd.DataFrame) -> pd.DataFrame:
        """
        Build a per-column data type summary.

        Args:
            df: The DataFrame to inspect.

        Returns:
            A DataFrame with columns ["Column", "Data Type", "Unique Values"].
        """
        summary = pd.DataFrame({
            "Column": df.columns,
            "Data Type": [str(dtype) for dtype in df.dtypes],
            "Unique Values": [df[col].nunique(dropna=True) for col in df.columns],
        })
        return summary.reset_index(drop=True)

    @staticmethod
    def get_column_types(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
        """
        Split columns into numeric and categorical groups.

        Args:
            df: The DataFrame to inspect.

        Returns:
            A tuple (numeric_columns, categorical_columns).
        """
        numeric_columns = [
            col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])
        ]
        categorical_columns = [
            col for col in df.columns if col not in numeric_columns
        ]
        return numeric_columns, categorical_columns

    # ------------------------------------------------------------------
    # Missing values
    # ------------------------------------------------------------------
    @staticmethod
    def get_missing_values_summary(df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute missing-value counts and percentages per column.

        Args:
            df: The DataFrame to inspect.

        Returns:
            A DataFrame with columns ["Column", "Missing Count", "Missing %"],
            sorted by Missing Count descending. Includes every column, even
            those with zero missing values, so the caller can display a
            complete picture of data quality.
        """
        missing_count = df.isnull().sum()
        missing_percent = (missing_count / len(df) * 100).round(2)

        summary = pd.DataFrame({
            "Column": missing_count.index,
            "Missing Count": missing_count.values,
            "Missing %": missing_percent.values,
        })
        summary = summary.sort_values(
            by="Missing Count", ascending=False
        ).reset_index(drop=True)
        return summary

    # ------------------------------------------------------------------
    # Duplicates
    # ------------------------------------------------------------------
    @staticmethod
    def get_duplicate_rows_count(df: pd.DataFrame) -> int:
        """
        Count the number of fully duplicated rows in the dataset.

        Args:
            df: The DataFrame to inspect.

        Returns:
            The number of duplicate rows (all columns identical).
        """
        return int(df.duplicated().sum())

    # ------------------------------------------------------------------
    # Summary statistics
    # ------------------------------------------------------------------
    @staticmethod
    def get_summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate descriptive summary statistics for every column.

        Uses pandas' describe(include="all") so both numeric columns
        (mean, std, min, max, quartiles) and categorical columns (count,
        unique, top, freq) are represented in a single table.

        Args:
            df: The DataFrame to inspect.

        Returns:
            A transposed statistics DataFrame, one row per original column,
            with an added "Column" column and numeric values rounded to 4
            decimal places for readability.
        """
        stats = df.describe(include="all").transpose()
        stats = stats.round(4)
        stats.insert(0, "Column", stats.index)
        return stats.reset_index(drop=True)

    # ------------------------------------------------------------------
    # Filesystem helpers
    # ------------------------------------------------------------------
    @staticmethod
    def ensure_directory_exists(path: str) -> None:
        """
        Create a directory (and any missing parents) if it does not exist.

        Used to guarantee the models/ directory is present before a
        trained model is saved to disk.

        Args:
            path: Directory path to create.
        """
        os.makedirs(path, exist_ok=True)