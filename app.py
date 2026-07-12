"""
app.py
======
Streamlit front-end for AutoML Studio.

This is the entry point of the application. It wires together the three
core modules:
    - src.utils.DataUtils        -> CSV loading + EDA (shape, dtypes,
                                     missing values, duplicates, statistics)
    - src.ml_pipeline.AutoMLPipeline -> preprocessing, multi-model training,
                                     evaluation, best-model selection, and
                                     model persistence
    - src.visualization.Visualizer   -> Plotly/Matplotlib charts for the
                                     trained models' metrics

The file is organized as a series of small, single-purpose render_*
functions plus one run_training() function, orchestrated by main(). This
keeps each function easy to explain individually (useful for interview
walkthroughs) while main() reads as a high-level table of contents for the
whole app.

Author: AutoML Studio
"""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd
import streamlit as st

from src.ml_pipeline import AutoMLPipeline
from src.utils import DataUtils
from src.visualization import Visualizer

# ----------------------------------------------------------------------
# Module-level configuration
# ----------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODELS_DIR = "models"
RANDOM_STATE = 42
DEFAULT_TEST_SIZE = 0.2


# ------------------------------------------------------------------
# Page setup
# ------------------------------------------------------------------
def configure_page() -> None:
    """Configure Streamlit page metadata and inject custom CSS styling."""
    st.set_page_config(
        page_title="AutoML Studio",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css()


def _inject_custom_css() -> None:
    """Inject a small custom stylesheet for a cleaner, more polished look."""
    st.markdown(
        """
        <style>
            .main-title {
                font-size: 2.6rem;
                font-weight: 800;
                background: linear-gradient(90deg, #4C78A8, #54A24B);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                margin-bottom: 0rem;
            }
            .subtitle {
                color: #6b7280;
                font-size: 1.05rem;
                margin-top: 0rem;
                margin-bottom: 1.5rem;
            }
            .best-model-banner {
                background: linear-gradient(90deg, #2ECC71, #27AE60);
                color: white;
                padding: 1rem 1.5rem;
                border-radius: 0.6rem;
                font-size: 1.15rem;
                font-weight: 600;
                margin-bottom: 1rem;
            }
            div[data-testid="stMetric"] {
                background-color: #f8f9fb;
                border: 1px solid #e5e7eb;
                border-radius: 0.6rem;
                padding: 0.8rem 0.6rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    """Render the app's title and subtitle."""
    st.markdown('<p class="main-title">🤖 AutoML Studio</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="subtitle">Upload any CSV, pick a target column, and automatically '
        "train, evaluate, and download the best classification model.</p>",
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
def render_sidebar():
    """
    Render the sidebar controls.

    Returns:
        The uploaded file object (Streamlit UploadedFile) or None if
        nothing has been uploaded yet.
    """
    with st.sidebar:
        st.header("📁 Upload Dataset")
        uploaded_file = st.file_uploader(
            "Choose a CSV file", type=["csv"], help="Upload any tabular CSV dataset."
        )

        st.divider()
        st.header("⚙️ Training Settings")
        st.session_state["test_size"] = st.slider(
            "Test set size",
            min_value=0.1,
            max_value=0.4,
            value=st.session_state.get("test_size", DEFAULT_TEST_SIZE),
            step=0.05,
            help="Fraction of the data held out for evaluating the models.",
        )

        st.divider()
        if st.button("🔄 Reset App", width='stretch'):
            st.session_state.clear()
            st.rerun()

        st.divider()
        st.caption(
            "Built with Streamlit, scikit-learn, Plotly, and Matplotlib."
        )

    return uploaded_file


# ------------------------------------------------------------------
# Data loading
# ------------------------------------------------------------------
@st.cache_data(show_spinner="Loading dataset...")
def load_dataset(file) -> pd.DataFrame:
    """
    Load an uploaded CSV file into a DataFrame, cached by file content.

    Args:
        file: The Streamlit UploadedFile object.

    Returns:
        The loaded DataFrame.
    """
    return DataUtils.load_csv(file)


# ------------------------------------------------------------------
# Dataset overview (EDA)
# ------------------------------------------------------------------
def render_dataset_overview(df: pd.DataFrame) -> None:
    """
    Render the full EDA section: preview, info/types, missing values, stats.

    Args:
        df: The loaded dataset.
    """
    st.subheader("🔍 Dataset Overview")
    tab_preview, tab_info, tab_missing, tab_stats = st.tabs(
        ["Preview", "Info & Data Types", "Missing Values", "Summary Statistics"]
    )

    with tab_preview:
        st.dataframe(df.head(10), width='stretch')

    with tab_info:
        basic_info = DataUtils.get_basic_info(df)
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Rows", f"{basic_info['rows']:,}")
        col2.metric("Columns", basic_info["columns"])
        col3.metric("Duplicate Rows", basic_info["duplicate_rows"])
        col4.metric("Memory Usage", f"{basic_info['memory_usage_mb']} MB")

        st.markdown("**Column Data Types**")
        st.dataframe(DataUtils.get_dtypes_summary(df), width='stretch', hide_index=True)

    with tab_missing:
        missing_df = DataUtils.get_missing_values_summary(df)
        total_missing = int(missing_df["Missing Count"].sum())

        if total_missing == 0:
            st.success("✅ No missing values found in this dataset.")
        else:
            st.warning(
                f"⚠️ Found {total_missing:,} missing values across "
                f"{(missing_df['Missing Count'] > 0).sum()} column(s). "
                "These will be automatically imputed during preprocessing."
            )
            chart_data = missing_df[missing_df["Missing Count"] > 0].set_index("Column")
            st.bar_chart(chart_data["Missing Count"])

        st.dataframe(missing_df, width='stretch', hide_index=True)

    with tab_stats:
        st.dataframe(DataUtils.get_summary_statistics(df), width='stretch', hide_index=True)


# ------------------------------------------------------------------
# Target selection
# ------------------------------------------------------------------
def render_target_selection(df: pd.DataFrame) -> str:
    """
    Render the target column selector.

    Args:
        df: The loaded dataset.

    Returns:
        The name of the column selected as the prediction target.
    """
    st.subheader("🎯 Target Column")
    target_column = st.selectbox(
        "Select the column you want to predict:",
        options=df.columns.tolist(),
        help="This is the label the models will learn to classify.",
    )
    return target_column


# ------------------------------------------------------------------
# Training
# ------------------------------------------------------------------
def run_training(df: pd.DataFrame, target_column: str, test_size: float) -> None:
    """
    Execute the full training pipeline and store results in session state.

    Args:
        df: The dataset to train on.
        target_column: The column to predict.
        test_size: Fraction of data reserved for testing.
    """
    with st.spinner("Training 6 models... this usually takes a few seconds."):
        pipeline = AutoMLPipeline(test_size=test_size, random_state=RANDOM_STATE)

        X_train, X_test, y_train, y_test = pipeline.preprocess_data(df, target_column)
        results_df, trained_models = pipeline.train_all_models(
            X_train, X_test, y_train, y_test
        )
        best_name, best_model, best_metrics = pipeline.get_best_model(
            results_df, trained_models
        )

        DataUtils.ensure_directory_exists(MODELS_DIR)
        model_path = f"{MODELS_DIR}/best_model.pkl"
        pipeline.save_model(best_model, best_name, model_path)

    st.session_state["results_df"] = results_df
    st.session_state["best_name"] = best_name
    st.session_state["best_metrics"] = best_metrics
    st.session_state["model_path"] = model_path
    st.session_state["trained_signature"] = (
        st.session_state.get("uploaded_file_name"),
        target_column,
        test_size,
    )

    st.success(f"✅ Training complete! Best model: **{best_name}**")


# ------------------------------------------------------------------
# Results display
# ------------------------------------------------------------------
def render_results() -> None:
    """Render the results table, best-model banner, charts, and download button."""
    results_df: pd.DataFrame = st.session_state["results_df"]
    best_name: str = st.session_state["best_name"]
    best_metrics: dict = st.session_state["best_metrics"]
    model_path: str = st.session_state["model_path"]

    st.divider()
    st.subheader("🏆 Results")

    st.markdown(
        f'<div class="best-model-banner">🏆 Best Model: {best_name} '
        f'&nbsp;|&nbsp; Accuracy: {best_metrics["Accuracy"]:.2%}</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{best_metrics['Accuracy']:.2%}")
    col2.metric("Precision", f"{best_metrics['Precision']:.2%}")
    col3.metric("Recall", f"{best_metrics['Recall']:.2%}")
    col4.metric("F1 Score", f"{best_metrics['F1 Score']:.2%}")

    st.markdown("**📋 Full Results Table**")
    st.dataframe(results_df, width='stretch', hide_index=True)

    st.markdown("**📊 Metric Comparisons**")
    chart_tabs = st.tabs(
        ["Accuracy", "Precision", "Recall", "F1 Score", "All Metrics", "Summary Image"]
    )

    for tab, metric in zip(chart_tabs[:4], Visualizer.VALID_METRICS):
        with tab:
            fig = Visualizer.plot_metric_comparison(results_df, metric)
            st.plotly_chart(fig, width='stretch')

    with chart_tabs[4]:
        fig_all = Visualizer.plot_all_metrics_comparison(results_df)
        st.plotly_chart(fig_all, width='stretch')

    with chart_tabs[5]:
        fig_mpl = Visualizer.plot_metrics_matplotlib(results_df)
        st.pyplot(fig_mpl, width='stretch')

    st.markdown("**⬇️ Download Best Model**")
    with open(model_path, "rb") as model_file:
        st.download_button(
            label=f"Download {best_name} (.pkl)",
            data=model_file,
            file_name=f"{best_name.replace(' ', '_').lower()}_model.pkl",
            mime="application/octet-stream",
            width='content',
        )


# ------------------------------------------------------------------
# Main application flow
# ------------------------------------------------------------------
def main() -> None:
    """Orchestrate the full application: page setup, upload, EDA, training, results."""
    configure_page()
    render_header()

    uploaded_file = render_sidebar()

    if uploaded_file is None:
        st.info("👈 Upload a CSV file from the sidebar to get started.")
        return

    st.session_state["uploaded_file_name"] = uploaded_file.name

    try:
        df = load_dataset(uploaded_file)
    except ValueError as exc:
        st.error(f"❌ {exc}")
        return

    is_valid, error_message = DataUtils.validate_dataframe(df)
    if not is_valid:
        st.error(f"❌ Dataset validation failed: {error_message}")
        return

    render_dataset_overview(df)

    st.divider()
    target_column = render_target_selection(df)
    test_size = st.session_state.get("test_size", DEFAULT_TEST_SIZE)

    if st.button("🚀 Train Models", type="primary"):
        run_training(df, target_column, test_size)

    current_signature = (uploaded_file.name, target_column, test_size)
    has_matching_results = st.session_state.get("trained_signature") == current_signature

    if has_matching_results:
        render_results()
    elif "results_df" in st.session_state:
        st.info(
            "⚠️ The dataset, target column, or test size has changed. "
            "Click **Train Models** again to see updated results."
        )


if __name__ == "__main__":
    main()