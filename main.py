import io
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from model import (
    get_models,
    train_and_evaluate_clustering,
    train_and_evaluate_supervised,
)


def load_sample_data(name: str) -> pd.DataFrame:
    """Create clean offline sample datasets without importing sklearn.datasets."""
    rng = np.random.default_rng(42)

    if name == "Student Pass/Fail (Binary Classification)":
        n = 200
        study_hours = np.round(rng.uniform(0.5, 10.0, n), 1)
        attendance = np.round(rng.uniform(45, 100, n), 1)
        assignments = rng.integers(3, 11, n)
        sleep_hours = np.round(rng.uniform(4.5, 9.0, n), 1)
        score = 0.6 * study_hours + 0.05 * attendance + 0.4 * assignments + rng.normal(0, 0.8, n)
        passed = (score >= np.median(score)).astype(int)
        return pd.DataFrame({
            "study_hours": study_hours,
            "attendance": attendance,
            "assignments": assignments,
            "sleep_hours": sleep_hours,
            "passed": passed,
        })

    elif name == "Flower Species (Classification)":
        rows = []
        specs = [
            ("setosa",     [5.0, 3.4, 1.5, 0.2], [0.35, 0.35, 0.17, 0.1]),
            ("versicolor", [5.9, 2.8, 4.3, 1.3], [0.50, 0.31, 0.45, 0.2]),
            ("virginica",  [6.6, 3.0, 5.5, 2.0], [0.60, 0.32, 0.55, 0.27]),
        ]
        for label, means, stds in specs:
            vals = rng.normal(means, stds, size=(50, 4))
            for v in vals:
                rows.append({
                    "sepal_length": round(max(0.1, v[0]), 2),
                    "sepal_width":  round(max(0.1, v[1]), 2),
                    "petal_length": round(max(0.1, v[2]), 2),
                    "petal_width":  round(max(0.1, v[3]), 2),
                    "species": label,
                })
        return pd.DataFrame(rows)

    else:  # House Price (Regression)
        n = 200
        area_sqft = rng.integers(600, 3500, n)
        bedrooms = rng.integers(1, 6, n)
        age_years = rng.integers(0, 40, n)
        distance_km = np.round(rng.uniform(1.0, 25.0, n), 1)
        price = (
            area_sqft * 150
            + bedrooms * 18000
            - age_years * 2500
            - distance_km * 4000
            + rng.normal(0, 25000, n)
        )
        return pd.DataFrame({
            "area_sqft": area_sqft,
            "bedrooms": bedrooms,
            "age_years": age_years,
            "distance_km": distance_km,
            "price": np.round(price, 0),
        })


def build_summary_report(dataset_label: str, task: str, model_label: str, metrics: dict, n_rows: int, n_cols: int, features: list) -> str:
    """Create a clean plain-text evaluation summary report."""
    lines = [
        "EasyML Studio — Evaluation Summary Report",
        "=" * 42,
        f"Dataset      : {dataset_label} ({n_rows} rows x {n_cols} columns)",
        f"Task         : {task}",
        f"Model        : {model_label}",
        f"Features     : {', '.join(features)}",
        "",
        "Performance Metrics:",
        "-" * 42,
    ]
    for name, val in metrics.items():
        val_str = "N/A" if val is None else f"{val:.4f}"
        lines.append(f"{name:<18}: {val_str}")
    return "\n".join(lines) + "\n"


st.set_page_config(page_title="EasyML Studio", layout="wide")
st.title("EasyML Studio — Unified ML Interface")
st.write(
    "Upload a CSV dataset (or load a sample dataset), choose a task and algorithm, "
    "train and compare models, inspect graphs, and make live predictions."
)

# --- 1. Sidebar: Dataset & Task Selection ---
st.sidebar.header("1. Dataset")
data_source = st.sidebar.radio(
    "Choose data source", ["Use Sample Dataset", "Upload CSV"]
)

df = None
dataset_label = ""
if data_source == "Upload CSV":
    uploaded = st.sidebar.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        dataset_label = uploaded.name
else:
    sample_name = st.sidebar.selectbox(
        "Sample dataset",
        [
            "Flower Species (Classification)",
            "Student Pass/Fail (Binary Classification)",
            "House Price (Regression)",
        ],
    )
    df = load_sample_data(sample_name)
    dataset_label = sample_name

if df is None:
    st.info("Upload a CSV file or select a sample dataset from the sidebar to begin.")
    st.stop()

# --- 2. Task & Algorithm Configuration ---
st.sidebar.header("2. Task & Algorithm")
task = st.sidebar.selectbox("Select ML Task", ["Classification", "Regression", "Clustering"])

all_cols = df.columns.tolist()
target_col = None
model_name = None
test_size = 0.2
params = {}
n_clusters = 3

if task in ["Classification", "Regression"]:
    target_col = st.sidebar.selectbox("Select Target Column", all_cols, index=len(all_cols) - 1)
    default_features = [c for c in all_cols if c != target_col]
    feature_cols = st.sidebar.multiselect("Select Feature Columns", default_features, default=default_features)

    model_name = st.sidebar.selectbox("Select Algorithm", list(get_models(task, {}).keys()))
    test_size = st.sidebar.slider("Test Split Ratio", 0.1, 0.5, 0.2, 0.05)

    st.sidebar.header("3. Hyperparameters")
    if "Random Forest" in model_name:
        params["n_estimators"] = st.sidebar.slider("Number of Trees", 10, 300, 100, 10)
        depth = st.sidebar.number_input("Max Depth (0 = None)", min_value=0, max_value=50, value=0)
        params["max_depth"] = None if depth == 0 else int(depth)
    elif model_name == "Decision Tree":
        depth = st.sidebar.number_input("Max Depth (0 = None)", min_value=0, max_value=50, value=0)
        params["max_depth"] = None if depth == 0 else int(depth)
    elif model_name in ["SVM", "SVR"]:
        params["C"] = st.sidebar.number_input("Regularization (C)", min_value=0.01, max_value=100.0, value=1.0)
    elif model_name == "KNN":
        params["n_neighbors"] = st.sidebar.slider("Neighbors (k)", 1, 25, 5)
    elif model_name == "Ridge Regression":
        params["alpha"] = st.sidebar.number_input("Alpha", min_value=0.01, max_value=100.0, value=1.0)
else:
    feature_cols = st.sidebar.multiselect("Select Feature Columns", all_cols, default=all_cols)
    n_clusters = st.sidebar.slider("Number of Clusters (k)", 2, 10, 3)

# --- 3. Training Button ---
run_btn = st.sidebar.button("Train & Evaluate Model", type="primary")

if run_btn:
    if not feature_cols:
        st.error("Please select at least one feature column.")
    else:
        with st.spinner("Training model..."):
            try:
                if task in ["Classification", "Regression"]:
                    results = train_and_evaluate_supervised(
                        df, feature_cols, target_col, task, model_name, test_size, params
                    )
                    model_label = model_name
                else:
                    results = train_and_evaluate_clustering(df, feature_cols, n_clusters)
                    model_label = f"KMeans (k={n_clusters})"

                st.session_state["results"] = results
                st.session_state["task"] = task
                st.session_state["model_label"] = model_label
                st.session_state["dataset_label"] = dataset_label
                st.session_state["trained_features"] = list(feature_cols)
                st.session_state["trained_target"] = target_col
                st.session_state["trained_df"] = df.copy()
                st.success(f"Trained {model_label} successfully! Open the 'Train & Metrics' or 'Live Predict' tab.")
            except Exception as e:
                st.error(f"Training failed: {e}")

# --- 4. Organized Tabs ---
tab_data, tab_train, tab_compare, tab_predict = st.tabs([
    "Dataset",
    "Train & Metrics",
    "Compare Models",
    "Live Predict",
])

# === TAB 1: DATASET ===
with tab_data:
    st.subheader(f"Dataset: {dataset_label}")
    st.write(f"**Shape:** {df.shape[0]} rows × {df.shape[1]} columns")
    st.dataframe(df.sample(min(10, len(df)), random_state=42))

    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if not missing.empty:
        st.warning(f"Missing values detected (auto-imputed during training): {missing.to_dict()}")
    else:
        st.success("No missing values detected.")

    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] >= 2:
        st.markdown("**Feature Correlation Heatmap**")
        fig_corr, ax_corr = plt.subplots(figsize=(6, 4))
        sns.heatmap(num_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax_corr)
        st.pyplot(fig_corr)
        plt.close(fig_corr)

# === TAB 2: TRAIN & METRICS ===
with tab_train:
    if "results" not in st.session_state:
        st.info("Click **Train & Evaluate Model** in the left sidebar to see metrics and graphs.")
    else:
        results = st.session_state["results"]
        active_task = st.session_state["task"]
        st.subheader(f"Results — {active_task}: {st.session_state['model_label']}")

        metrics = results["metrics"]
        cols = st.columns(len(metrics))
        for col, (name, val) in zip(cols, metrics.items()):
            col.metric(name, "N/A" if val is None else f"{val:.4f}")

        st.divider()

        if active_task == "Classification":
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Confusion Matrix**")
                fig, ax = plt.subplots(figsize=(5, 4))
                sns.heatmap(
                    results["confusion_matrix"],
                    annot=True,
                    fmt="d",
                    cmap="Blues",
                    xticklabels=results["labels"],
                    yticklabels=results["labels"],
                    ax=ax,
                )
                ax.set_xlabel("Predicted")
                ax.set_ylabel("Actual")
                st.pyplot(fig)
                plt.close(fig)

            with c2:
                if "roc" in results:
                    st.markdown(f"**ROC Curve (AUC = {results['roc']['auc']:.3f})**")
                    fig, ax = plt.subplots(figsize=(5, 4))
                    ax.plot(results["roc"]["fpr"], results["roc"]["tpr"], label="ROC Curve")
                    ax.plot([0, 1], [0, 1], "k--", label="Random")
                    ax.set_xlabel("False Positive Rate")
                    ax.set_ylabel("True Positive Rate")
                    ax.legend()
                    st.pyplot(fig)
                    plt.close(fig)
                elif "feature_importance" in results:
                    st.markdown("**Top Feature Importances**")
                    fig, ax = plt.subplots(figsize=(5, 4))
                    fi = results["feature_importance"].sort_values("Importance")
                    ax.barh(fi["Feature"], fi["Importance"])
                    ax.set_xlabel("Importance")
                    st.pyplot(fig)
                    plt.close(fig)
                else:
                    st.markdown("**Prediction Distribution**")
                    fig, ax = plt.subplots(figsize=(5, 4))
                    pd.Series(results["y_pred"]).value_counts().sort_index().plot(kind="bar", ax=ax)
                    ax.set_xlabel("Predicted Class")
                    ax.set_ylabel("Count")
                    st.pyplot(fig)
                    plt.close(fig)

        elif active_task == "Regression":
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Actual vs Predicted**")
                fig, ax = plt.subplots(figsize=(5, 4))
                y_test = results["y_test"]
                y_pred = results["y_pred"]
                ax.scatter(y_test, y_pred, alpha=0.6)
                mn, mx = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
                ax.plot([mn, mx], [mn, mx], "r--", label="Ideal Fit")
                ax.set_xlabel("Actual Values")
                ax.set_ylabel("Predicted Values")
                ax.legend()
                st.pyplot(fig)
                plt.close(fig)

            with c2:
                st.markdown("**Residual Plot**")
                fig, ax = plt.subplots(figsize=(5, 4))
                residuals = y_test - y_pred
                ax.scatter(y_pred, residuals, alpha=0.6)
                ax.axhline(0, color="r", linestyle="--")
                ax.set_xlabel("Predicted Values")
                ax.set_ylabel("Residuals (Actual - Predicted)")
                st.pyplot(fig)
                plt.close(fig)

        else:  # Clustering
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Cluster Visualization (2D PCA)**")
                fig, ax = plt.subplots(figsize=(5, 4))
                coords = results["pca_coords"]
                scatter = ax.scatter(
                    coords[:, 0], coords[:, 1], c=results["clusters"], cmap="tab10", alpha=0.75
                )
                ax.set_xlabel("PCA Component 1")
                ax.set_ylabel("PCA Component 2")
                plt.colorbar(scatter, ax=ax, label="Cluster")
                st.pyplot(fig)
                plt.close(fig)

            with c2:
                st.markdown("**Elbow Curve (Inertia vs k)**")
                k_vals, inertias = results["elbow"]
                fig, ax = plt.subplots(figsize=(5, 4))
                ax.plot(k_vals, inertias, marker="o")
                ax.set_xlabel("Number of Clusters (k)")
                ax.set_ylabel("Inertia")
                st.pyplot(fig)
                plt.close(fig)

        # Downloads (CSV + Model + Summary Report)
        st.divider()
        d1, d2, d3 = st.columns(3)
        with d1:
            if active_task in ["Classification", "Regression"]:
                csv_data = results["predictions_df"].to_csv(index=False).encode("utf-8")
                st.download_button("Download Predictions (CSV)", csv_data, "predictions.csv", "text/csv")
            else:
                csv_data = results["clustered_df"].to_csv(index=False).encode("utf-8")
                st.download_button("Download Clustered Data (CSV)", csv_data, "clustered_data.csv", "text/csv")

        with d2:
            buffer = io.BytesIO()
            joblib.dump(results["pipeline"], buffer)
            st.download_button(
                "Download Model (.joblib)", buffer.getvalue(), "trained_model.joblib"
            )

        with d3:
            trained_df = st.session_state.get("trained_df", df)
            report_text = build_summary_report(
                st.session_state.get("dataset_label", dataset_label),
                active_task,
                st.session_state["model_label"],
                metrics,
                trained_df.shape[0],
                trained_df.shape[1],
                st.session_state.get("trained_features", feature_cols),
            )
            st.download_button(
                "Download Report (.txt)", report_text.encode("utf-8"), "evaluation_report.txt", "text/plain"
            )

# === TAB 3: COMPARE MODELS ===
with tab_compare:
    st.subheader("Compare All Models Side-by-Side")
    if task == "Clustering":
        st.info("Model comparison is available for **Classification** and **Regression** tasks. For Clustering, see the Elbow Curve in **Train & Metrics** to compare cluster counts (k).")
    else:
        st.write(f"Run all supported **{task}** algorithms on `{dataset_label}` using the current target and feature columns.")
        if st.button("Compare All Models", type="primary"):
            if not feature_cols:
                st.error("Please select at least one feature column.")
            else:
                rows = []
                all_models = list(get_models(task, {}).keys())
                progress = st.progress(0)
                with st.spinner("Comparing all algorithms..."):
                    for i, name in enumerate(all_models):
                        try:
                            res = train_and_evaluate_supervised(
                                df, feature_cols, target_col, task, name, test_size, {}
                            )
                            row = {"Algorithm": name}
                            row.update(res["metrics"])
                            rows.append(row)
                        except Exception as e:
                            rows.append({"Algorithm": name, "Error": str(e)})
                        progress.progress((i + 1) / len(all_models))

                comp_df = pd.DataFrame(rows)
                score_col = "F1 Score" if task == "Classification" else "R2 Score"
                if score_col in comp_df.columns:
                    comp_df = comp_df.sort_values(score_col, ascending=False).reset_index(drop=True)
                st.session_state["comp_df"] = comp_df
                st.session_state["comp_score_col"] = score_col
                st.session_state["comp_task"] = task

        if "comp_df" in st.session_state:
            comp_df = st.session_state["comp_df"]
            score_col = st.session_state["comp_score_col"]
            if score_col in comp_df.columns and not comp_df.dropna(subset=[score_col]).empty:
                best_row = comp_df.dropna(subset=[score_col]).iloc[0]
                st.success(f"Best Model: **{best_row['Algorithm']}** ({score_col} = **{best_row[score_col]:.4f}**)")
            st.dataframe(comp_df)

            if score_col in comp_df.columns and not comp_df.dropna(subset=[score_col]).empty:
                fig_cmp, ax_cmp = plt.subplots(figsize=(7, 4))
                plot_df = comp_df.dropna(subset=[score_col]).sort_values(score_col, ascending=True)
                ax_cmp.barh(plot_df["Algorithm"], plot_df[score_col])
                if st.session_state["comp_task"] == "Regression":
                    ax_cmp.axvline(0, color="gray", linestyle="--")
                ax_cmp.set_xlabel(score_col)
                ax_cmp.set_title(f"Model Comparison by {score_col}")
                st.pyplot(fig_cmp)
                plt.close(fig_cmp)

# === TAB 4: LIVE PREDICT ===
with tab_predict:
    st.subheader("Make a Live Single Prediction")
    if "results" not in st.session_state:
        st.info("Train a model first using **Train & Evaluate Model** in the left sidebar.")
    else:
        trained_features = st.session_state["trained_features"]
        trained_df = st.session_state["trained_df"]
        active_task = st.session_state["task"]
        pipeline = st.session_state["results"]["pipeline"]

        st.write(f"Enter new values below for **{st.session_state['model_label']}** ({active_task}):")
        input_values = {}
        input_cols = st.columns(2)
        for i, col_name in enumerate(trained_features):
            series = trained_df[col_name]
            with input_cols[i % 2]:
                if pd.api.types.is_numeric_dtype(series):
                    med = series.median()
                    default_val = 0.0 if pd.isna(med) else float(med)
                    input_values[col_name] = st.number_input(col_name, value=default_val, key=f"pred_{col_name}")
                else:
                    options = sorted(series.dropna().astype(str).unique().tolist()) or [""]
                    input_values[col_name] = st.selectbox(col_name, options, key=f"pred_{col_name}")

        if st.button("Predict Now", type="primary"):
            try:
                input_df = pd.DataFrame([input_values])
                pred = pipeline.predict(input_df)[0]
                if active_task == "Classification":
                    st.success(f"Predicted Class: **{pred}**")
                    if hasattr(pipeline.named_steps["model"], "predict_proba"):
                        probs = pipeline.predict_proba(input_df)[0]
                        classes = pipeline.named_steps["model"].classes_
                        prob_df = pd.DataFrame({"Class": classes, "Probability": np.round(probs, 4)})
                        st.dataframe(prob_df)
                elif active_task == "Regression":
                    target_name = st.session_state.get("trained_target", "Value")
                    st.success(f"Predicted {target_name}: **{float(pred):,.2f}**")
                else:
                    st.success(f"Assigned Cluster: **Cluster {int(pred)}**")
            except Exception as e:
                st.error(f"Prediction failed: {e}")