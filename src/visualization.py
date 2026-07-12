"""
visualization.py
=================
Chart-generation utilities for AutoML Studio.

This module defines the Visualizer class, which turns the results_df
produced by AutoMLPipeline.train_all_models() into the charts required by
the UI: per-metric model comparisons (Accuracy, Precision, Recall, F1) and
a combined overview. Plotly is used for the interactive in-app charts;
Matplotlib is used to generate a static 2x2 summary figure suitable for
downloading or embedding in a report.

This module has no dependency on Streamlit itself -- it only builds and
returns figure objects (plotly.graph_objects.Figure / matplotlib.figure.Figure).
app.py is responsible for rendering them (st.plotly_chart / st.pyplot).

Author: AutoML Studio
"""

from __future__ import annotations

import logging
from typing import List

import matplotlib

# Use a non-interactive backend so this module works in headless
# environments (e.g. servers, CI) without requiring a display.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402  (import order required after backend set)
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402

logger = logging.getLogger(__name__)


class Visualizer:
    """
    Stateless collection of chart-building utilities for model results.

    All methods are static: they take a results DataFrame (columns
    ["Model", "Accuracy", "Precision", "Recall", "F1 Score"]) and return a
    ready-to-render figure object. No Streamlit calls happen in this module.
    """

    # Valid metric columns, and a fixed color per metric so the same metric
    # always renders in the same color across every chart in the app.
    VALID_METRICS: List[str] = ["Accuracy", "Precision", "Recall", "F1 Score"]

    METRIC_COLORS = {
        "Accuracy": "#4C78A8",
        "Precision": "#54A24B",
        "Recall": "#E45756",
        "F1 Score": "#F2A93B",
    }

    BEST_MODEL_COLOR = "#2ECC71"
    DEFAULT_BAR_COLOR = "#A0AEC0"

    # ------------------------------------------------------------------
    # Internal validation
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_results_df(results_df: pd.DataFrame, metric: str = None) -> None:
        """
        Validate that results_df has the expected shape/columns.

        Args:
            results_df: The metrics DataFrame to validate.
            metric: If provided, also checks this metric column exists.

        Raises:
            ValueError: If results_df is empty, missing the "Model" column,
                or missing the requested metric column.
        """
        if results_df is None or results_df.empty:
            raise ValueError("results_df is empty; nothing to plot.")

        if "Model" not in results_df.columns:
            raise ValueError("results_df must contain a 'Model' column.")

        if metric is not None and metric not in results_df.columns:
            raise ValueError(f"Metric '{metric}' not found in results_df columns.")

    # ------------------------------------------------------------------
    # Single-metric comparison (Plotly)
    # ------------------------------------------------------------------
    @staticmethod
    def plot_metric_comparison(results_df: pd.DataFrame, metric: str) -> go.Figure:
        """
        Build an interactive bar chart comparing all models on one metric.

        The bar for the top-performing model on this metric is highlighted
        in a distinct color; all other bars share a neutral color.

        Args:
            results_df: DataFrame with a "Model" column and metric columns
                (as produced by AutoMLPipeline.train_all_models()).
            metric: Which metric column to plot. Must be one of
                Visualizer.VALID_METRICS.

        Returns:
            A Plotly Figure ready to be rendered with st.plotly_chart().

        Raises:
            ValueError: If metric is not a recognized column, or results_df
                is invalid.
        """
        Visualizer._validate_results_df(results_df, metric)
        if metric not in Visualizer.VALID_METRICS:
            raise ValueError(
                f"metric must be one of {Visualizer.VALID_METRICS}, got '{metric}'."
            )

        sorted_df = results_df.sort_values(by=metric, ascending=False).reset_index(drop=True)

        # Highlight the best-performing model's bar distinctly from the rest.
        bar_colors = [
            Visualizer.BEST_MODEL_COLOR if i == 0 else Visualizer.DEFAULT_BAR_COLOR
            for i in range(len(sorted_df))
        ]

        fig = go.Figure(
            data=[
                go.Bar(
                    x=sorted_df["Model"],
                    y=sorted_df[metric],
                    marker_color=bar_colors,
                    text=sorted_df[metric].apply(lambda v: f"{v:.4f}"),
                    textposition="outside",
                )
            ]
        )

        fig.update_layout(
            title=f"{metric} Comparison Across Models",
            xaxis_title="Model",
            yaxis_title=metric,
            yaxis=dict(range=[0, 1.05]),
            template="plotly_white",
            showlegend=False,
            height=420,
        )

        return fig

    # ------------------------------------------------------------------
    # Combined comparison (Plotly)
    # ------------------------------------------------------------------
    @staticmethod
    def plot_all_metrics_comparison(results_df: pd.DataFrame) -> go.Figure:
        """
        Build a single grouped bar chart comparing all four metrics for
        every model side by side.

        Args:
            results_df: DataFrame with a "Model" column and all four
                metric columns.

        Returns:
            A Plotly Figure ready to be rendered with st.plotly_chart().

        Raises:
            ValueError: If results_df is invalid or missing a required
                metric column.
        """
        Visualizer._validate_results_df(results_df)
        for metric in Visualizer.VALID_METRICS:
            if metric not in results_df.columns:
                raise ValueError(f"results_df is missing required column '{metric}'.")

        fig = go.Figure()

        for metric in Visualizer.VALID_METRICS:
            fig.add_trace(
                go.Bar(
                    name=metric,
                    x=results_df["Model"],
                    y=results_df[metric],
                    marker_color=Visualizer.METRIC_COLORS[metric],
                )
            )

        fig.update_layout(
            title="All Metrics Comparison Across Models",
            xaxis_title="Model",
            yaxis_title="Score",
            yaxis=dict(range=[0, 1.05]),
            barmode="group",
            template="plotly_white",
            legend_title="Metric",
            height=480,
        )

        return fig

    # ------------------------------------------------------------------
    # Matplotlib static summary (2x2 grid)
    # ------------------------------------------------------------------
    @staticmethod
    def plot_metrics_matplotlib(results_df: pd.DataFrame) -> plt.Figure:
        """
        Build a static 2x2 grid of bar charts, one per metric.

        This complements the interactive Plotly charts by providing a
        single static image (via Matplotlib) that can be downloaded or
        embedded directly in a report -- useful since Plotly figures are
        not easily exported as flat images without extra dependencies.

        Args:
            results_df: DataFrame with a "Model" column and all four
                metric columns.

        Returns:
            A Matplotlib Figure, ready for st.pyplot(fig) or fig.savefig().

        Raises:
            ValueError: If results_df is invalid or missing a required
                metric column.
        """
        Visualizer._validate_results_df(results_df)
        for metric in Visualizer.VALID_METRICS:
            if metric not in results_df.columns:
                raise ValueError(f"results_df is missing required column '{metric}'.")

        fig, axes = plt.subplots(2, 2, figsize=(12, 9))
        axes_flat = axes.flatten()

        for ax, metric in zip(axes_flat, Visualizer.VALID_METRICS):
            sorted_df = results_df.sort_values(by=metric, ascending=False)
            colors = [
                Visualizer.BEST_MODEL_COLOR if i == 0 else Visualizer.DEFAULT_BAR_COLOR
                for i in range(len(sorted_df))
            ]

            ax.bar(sorted_df["Model"], sorted_df[metric], color=colors)
            ax.set_title(f"{metric} Comparison", fontsize=12, fontweight="bold")
            ax.set_ylabel(metric)
            ax.set_ylim(0, 1.05)
            ax.tick_params(axis="x", rotation=30)

            for i, value in enumerate(sorted_df[metric]):
                ax.text(i, value + 0.02, f"{value:.3f}", ha="center", fontsize=8)

        fig.suptitle("Model Performance Summary", fontsize=15, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.96])

        return fig