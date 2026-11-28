"""Interactive employee salary prediction dashboard."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_NAMES = ("linear_regression assignment.joblib", "linear_regression_model.joblib")
DEFAULT_SCALER = "scaler.joblib"
DEFAULT_COLUMNS = "model_columns.joblib"
DEFAULT_WEIGHTS = "model_weights.json"
DEFAULT_DATASET = "Salary_Data.csv"

st.set_page_config(page_title="Employee Salary Prediction & ML Insights", layout="wide")


def first_existing(*names: str) -> Path | None:
    return next((ROOT / name for name in names if (ROOT / name).is_file()), None)


def read_joblib(upload: Any | None, path: Path | None) -> Any | None:
    if upload is not None:
        upload.seek(0)
        return joblib.load(upload)
    if path and path.is_file():
        return joblib.load(path)
    return None


def read_json(upload: Any | None, path: Path | None) -> tuple[dict[str, Any] | None, str | None]:
    try:
        if upload is not None:
            return json.loads(upload.getvalue().decode("utf-8-sig")), upload.name
        if path and path.is_file():
            return json.loads(path.read_text(encoding="utf-8-sig")), path.name
    except Exception as exc:
        st.error(f"Could not read weights JSON: {exc}")
    return None, None


def get_features(columns_obj: Any, weights: dict[str, Any] | None, model: Any) -> list[str]:
    if columns_obj is not None:
        if isinstance(columns_obj, pd.DataFrame):
            columns_obj = list(columns_obj.columns)
        elif isinstance(columns_obj, dict):
            columns_obj = columns_obj.get("features", columns_obj.get("columns", list(columns_obj)))
        if isinstance(columns_obj, (list, tuple, np.ndarray, pd.Index)):
            return [str(x) for x in columns_obj]
    if weights and isinstance(weights.get("features"), list):
        return [str(x) for x in weights["features"]]
    names = getattr(model, "feature_names_in_", None)
    if names is not None:
        return [str(x) for x in names]
    # Keep the form dimension-compatible for older bundles that omit column names.
    model_size = getattr(model, "n_features_in_", None)
    if model_size is None and weights and weights.get("coefficients") is not None:
        model_size = len(np.asarray(weights["coefficients"]).reshape(-1))
    if model_size is not None:
        count = int(model_size)
        if count == 2:
            return ["Age", "Years of Experience"]
        return [f"Feature {i + 1}" for i in range(count)]
    # A readable fallback for legacy two-input salary models.
    return ["Age", "Years of Experience"]


def categorical_groups(features: list[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    known = ("Education Level", "Gender")
    numeric_names = {"age", "years_of_experience", "years of experience", "experience", "annual_salary", "salary"}
    for feature in features:
        for prefix in known:
            if feature.startswith(prefix + "_"):
                groups.setdefault(prefix, []).append(feature[len(prefix) + 1 :])
                break
        else:
            # Infer other one-hot groups while avoiding common multiword numeric fields.
            if "_" in feature and not re.search(r"\d", feature) and feature.lower() not in numeric_names:
                prefix, suffix = feature.split("_", 1)
                if prefix.lower() not in {"years", "annual", "base"} and suffix:
                    groups.setdefault(prefix, []).append(suffix)
    return groups


def nice_group(group: str) -> str:
    return group.replace("_", " ")


def base_category(group: str) -> str:
    normalized = group.lower()
    if normalized == "gender":
        return "Female"
    if normalized == "education level":
        return "Bachelor's"
    return "Other / baseline"


def numeric_default(feature: str) -> tuple[float, float, float, float]:
    low = feature.lower()
    if "age" in low:
        return 18, 80, 30, 1
    if "experience" in low or "tenure" in low:
        return 0, 60, 5, 0.5
    if "year" in low:
        return 0, 60, 5, 0.5
    return 0, 1_000_000, 0, 1


def make_form(features: list[str]) -> tuple[dict[str, float], dict[str, str]]:
    numeric: dict[str, float] = {}
    categorical: dict[str, str] = {}
    groups = categorical_groups(features)
    excluded = {f"{group}_{cat}" for group, cats in groups.items() for cat in cats}
    left, right = st.columns(2)
    for index, feature in enumerate(features):
        if feature in excluded:
            continue
        with (left if index % 2 == 0 else right):
            if feature in groups:
                continue
            lo, hi, default, step = numeric_default(feature)
            value = st.number_input(feature.replace("_", " "), min_value=float(lo), max_value=float(hi), value=float(default), step=float(step), key=f"input_{feature}")
            numeric[feature] = float(value)
    for index, (group, categories) in enumerate(groups.items()):
        options = list(dict.fromkeys([base_category(group), *categories]))
        with (left if index % 2 == 0 else right):
            categorical[group] = st.selectbox(nice_group(group), options, key=f"select_{group}")
    return numeric, categorical


def input_frame(numeric: dict[str, float], categorical: dict[str, str], features: list[str]) -> pd.DataFrame:
    raw: dict[str, Any] = dict(numeric)
    raw.update(categorical)
    return pd.DataFrame([raw])


def align_frame(raw: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    encoded = pd.get_dummies(raw)
    return encoded.reindex(columns=features, fill_value=0)


def coefs_intercept(model: Any) -> tuple[np.ndarray | None, np.ndarray | None]:
    coef = getattr(model, "coef_", None)
    intercept = getattr(model, "intercept_", None)
    if coef is None:
        return None, None
    coef_arr = np.asarray(coef, dtype=float)
    if coef_arr.ndim > 1:
        coef_arr = coef_arr[0]
    intercept_arr = np.asarray(0.0 if intercept is None else intercept, dtype=float).reshape(-1)
    return coef_arr.reshape(-1), np.array([intercept_arr[0] if len(intercept_arr) else 0.0])


def weights_arrays(weights: dict[str, Any] | None, model: Any, features: list[str]) -> tuple[list[str], np.ndarray | None, float | None]:
    if weights:
        try:
            names = weights.get("features")
            coefficients = weights.get("coefficients")
            intercept = weights.get("intercept")
            if coefficients is not None:
                arr = np.asarray(coefficients, dtype=float).reshape(-1)
                if names is None:
                    names = features if len(features) == len(arr) else [f"Feature {i + 1}" for i in range(len(arr))]
                if len(names) == len(arr):
                    return [str(x) for x in names], arr, float(np.asarray(intercept if intercept is not None else 0, dtype=float).reshape(-1)[0])
        except (TypeError, ValueError, IndexError):
            pass
    coef, intercept_arr = coefs_intercept(model)
    if coef is not None and len(coef) == len(features):
        return features, coef, float(intercept_arr[0])
    return features, None, None


def currency(value: float) -> str:
    return f"${value:,.2f}"


def plot_contributions(names: list[str], values: np.ndarray) -> go.Figure:
    order = np.argsort(values)
    colors = ["#e57373" if values[i] < 0 else "#31b59a" for i in order]
    fig = go.Figure(go.Bar(x=values[order], y=np.asarray(names)[order], orientation="h", marker_color=colors, hovertemplate="%{y}<br>Contribution: $%{x:,.2f}<extra></extra>"))
    fig.update_layout(height=max(360, min(700, len(names) * 26)), margin=dict(l=10, r=10, t=15, b=10), xaxis_title="Contribution to predicted salary ($)", yaxis_title=None, template="plotly_white")
    fig.add_vline(x=0, line_color="#667085", line_width=1)
    return fig


def load_dataset(upload: Any | None, path: Path | None) -> tuple[pd.DataFrame | None, str | None, str | None]:
    try:
        if upload is not None:
            upload.seek(0)
            return pd.read_csv(upload), upload.name, None
        if path and path.is_file():
            return pd.read_csv(path), path.name, None
    except Exception as exc:
        return None, None, str(exc)
    return None, None, None


def find_col(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    by_lower = {c.lower().strip().replace("_", " "): c for c in columns}
    for candidate in candidates:
        if candidate in by_lower:
            return by_lower[candidate]
    return None


def main() -> None:
    st.title("Employee Salary Prediction & ML Insights")
    st.caption("Explore salary patterns and estimate compensation with a Linear Regression model.")

    with st.sidebar:
        st.header("Model bundle")
        st.write("Upload files to override the default local bundle.")
        up_model = st.file_uploader("Model (.joblib / .pkl)", type=["joblib", "pkl"], key="up_model")
        up_scaler = st.file_uploader("Scaler (optional)", type=["joblib", "pkl"], key="up_scaler")
        up_columns = st.file_uploader("Feature columns (optional)", type=["joblib", "pkl"], key="up_columns")
        up_weights = st.file_uploader("Model weights JSON (optional)", type=["json"], key="up_weights")
        up_csv = st.file_uploader("Dataset CSV (optional)", type=["csv"], key="up_csv")

    # A dataset upload alone changes the explorer data, not the active model.
    custom_active = any(upload is not None for upload in (up_model, up_scaler, up_columns, up_weights))
    model_path = first_existing(*DEFAULT_MODEL_NAMES)
    scaler_path = first_existing(DEFAULT_SCALER)
    columns_path = first_existing(DEFAULT_COLUMNS)
    weights_path = first_existing(DEFAULT_WEIGHTS)
    dataset_path = first_existing(DEFAULT_DATASET)

    st.sidebar.divider()
    st.sidebar.markdown("**Active source**")
    st.sidebar.success("Custom Uploaded Model" if custom_active else "Default Local Model")
    active_files: list[str] = []
    active_sources = (
        ("Model", up_model, model_path if not custom_active or up_model is None else None),
        ("Scaler", up_scaler, scaler_path if not custom_active else None),
        ("Feature columns", up_columns, columns_path if not custom_active else None),
        ("Weights", up_weights, weights_path if not custom_active else None),
        ("Dataset", up_csv, dataset_path if not custom_active else None),
    )
    for label, upload, path in active_sources:
        if upload is not None:
            active_files.append(f"{label}: {upload.name}")
        elif path and path.is_file():
            active_files.append(f"{label}: {path.name} (local)")
        elif label in ("Scaler", "Dataset"):
            active_files.append(f"{label}: omitted (optional)")
        else:
            active_files.append(f"{label}: not provided")
    st.sidebar.caption("Loaded files")
    for item in active_files:
        st.sidebar.write(f"• {item}")

    try:
        # The default model can remain the estimator when a user uploads only
        # auxiliary files. For a custom estimator, avoid mixing in unrelated
        # local columns, weights, or scaler files.
        model = read_joblib(up_model, model_path)
        if model is None:
            st.error("No model was found. Upload a model or add the default model file to the project root.")
            st.stop()
        scaler = read_joblib(up_scaler, scaler_path if not custom_active else None)
        columns_obj = read_joblib(up_columns, columns_path if not custom_active else None)
        weights, weights_source = read_json(up_weights, weights_path if not custom_active else None)
        features = get_features(columns_obj, weights, model)
    except Exception as exc:
        st.error(f"Unable to load the model bundle: {exc}")
        st.stop()

    dataset, dataset_source, dataset_error = load_dataset(up_csv, dataset_path if not custom_active else None)
    if dataset_error:
        st.sidebar.error(f"Could not load dataset: {dataset_error}")

    tab_predict, tab_weights, tab_data = st.tabs(["Salary Predictor & Contribution Breakdown", "Model Weights & Feature Insights", "Dataset Explorer"])

    with tab_predict:
        st.subheader("Estimate an employee's salary")
        form_col, result_col = st.columns([0.95, 1.35], gap="large")
        with form_col:
            st.markdown("#### Employee details")
            with st.form("prediction_form"):
                numeric_inputs, categorical_inputs = make_form(features)
                submitted = st.form_submit_button("Predict salary", type="primary", use_container_width=True)
        bundle_signature = tuple(active_files)
        if st.session_state.get("bundle_signature") != bundle_signature:
            st.session_state.prediction = None
            st.session_state.bundle_signature = bundle_signature
        if "prediction" not in st.session_state:
            st.session_state.prediction = None
        if submitted or st.session_state.prediction is None:
            try:
                raw = input_frame(numeric_inputs, categorical_inputs, features)
                aligned = align_frame(raw, features)
                model_input: Any = scaler.transform(aligned) if scaler is not None else aligned
                prediction = float(np.asarray(model.predict(model_input)).reshape(-1)[0])
                coef, intercept_arr = coefs_intercept(model)
                if coef is None or len(coef) != len(features):
                    _, json_coefs, json_intercept = weights_arrays(weights, model, features)
                    if json_coefs is not None and len(json_coefs) == len(features) and scaler is None:
                        coef, intercept_arr = json_coefs, np.array([json_intercept])
                contribution_names = features
                contributions = None
                intercept_value = None
                contribution_input = None
                if coef is not None and len(coef) == len(features):
                    transformed = np.asarray(model_input, dtype=float).reshape(-1)
                    contributions = transformed * coef
                    intercept_value = float(intercept_arr[0])
                    contribution_input = transformed
                st.session_state.prediction = (prediction, contribution_names, contributions, intercept_value, contribution_input)
                st.session_state.prediction_error = None
            except Exception as exc:
                st.session_state.prediction = None
                st.session_state.prediction_error = str(exc)
        with result_col:
            result = st.session_state.get("prediction")
            if st.session_state.get("prediction_error"):
                st.error(f"Prediction could not be calculated. Check that model, columns, and scaler dimensions are compatible. Details: {st.session_state.prediction_error}")
            elif result:
                prediction, contribution_names, contributions, intercept_value, contribution_input = result
                st.markdown("#### Predicted annual salary")
                st.metric("Estimated salary", currency(prediction))
                st.caption(f"Active model: {'custom upload' if custom_active else 'local project files'}")
                if contributions is not None:
                    st.markdown("#### Feature contribution breakdown")
                    st.caption("Each contribution is the model input value (scaled when a scaler is active) multiplied by its coefficient.")
                    st.plotly_chart(plot_contributions(contribution_names, contributions), use_container_width=True)
                    details = pd.DataFrame({"Feature": contribution_names, "Scaled feature value" if scaler is not None else "Feature value": contribution_input, "Coefficient": coef, "Contribution": contributions})
                    details = details.sort_values("Contribution", key=lambda s: s.abs(), ascending=False)
                    st.dataframe(details.style.format({details.columns[1]: "{:.4f}", "Coefficient": "{:.4f}", "Contribution": "${:,.2f}"}), hide_index=True, use_container_width=True)
                    st.caption(f"Prediction = intercept {currency(intercept_value)} + sum of feature contributions")
                else:
                    st.info("This estimator does not expose a coefficient vector aligned with the selected features, so an exact linear contribution breakdown is unavailable.")

    with tab_weights:
        st.subheader("Model weights & feature insights")
        names, coefficients, intercept = weights_arrays(weights, model, features)
        if coefficients is None or intercept is None:
            st.info("Weights are unavailable or do not match the active model's feature count. Upload a compatible weights JSON or use a model exposing coef_ and intercept_.")
        else:
            weights_df = pd.DataFrame({"Feature": names, "Coefficient": coefficients})
            pos = weights_df[weights_df.Coefficient > 0].sort_values("Coefficient", ascending=False)
            neg = weights_df[weights_df.Coefficient < 0].sort_values("Coefficient")
            strongest_positive = f"{pos.iloc[0]['Feature']} ({pos.iloc[0]['Coefficient']:,.2f})" if not pos.empty else "None"
            strongest_negative = f"{neg.iloc[0]['Feature']} ({neg.iloc[0]['Coefficient']:,.2f})" if not neg.empty else "None"
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Base intercept", currency(intercept))
            k2.metric("Number of features", f"{len(names):,}")
            k3.metric("Strongest positive driver", strongest_positive)
            k4.metric("Strongest negative driver", strongest_negative)
            st.plotly_chart(plot_contributions(names, coefficients), use_container_width=True)
            st.markdown("#### Coefficient table")
            st.dataframe(weights_df.sort_values("Coefficient", ascending=False).style.format({"Coefficient": "{:,.4f}"}), hide_index=True, use_container_width=True)
        with st.expander("Raw model weights JSON"):
            if weights is None:
                st.info("No weights JSON is available. The dashboard can still use coef_ and intercept_ from the model when provided.")
            else:
                st.json(weights)
                st.download_button("Download weights JSON", data=json.dumps(weights, indent=2), file_name=weights_source or "model_weights.json", mime="application/json")

    with tab_data:
        st.subheader("Dataset explorer")
        if dataset is None:
            st.info("No CSV dataset is active. Upload a CSV in the sidebar or add Salary_Data.csv to the project root to enable these charts.")
        else:
            dataset = dataset.copy()
            st.caption(f"Dataset: {dataset_source}")
            rows, cols, missing = st.columns(3)
            rows.metric("Total rows", f"{len(dataset):,}")
            cols.metric("Columns", f"{len(dataset.columns):,}")
            missing.metric("Missing values", f"{int(dataset.isna().sum().sum()):,}")
            salary_col = find_col(list(dataset.columns), ("salary", "annual salary", "salary usd", "income"))
            experience_col = find_col(list(dataset.columns), ("years of experience", "experience", "work experience"))
            education_col = find_col(list(dataset.columns), ("education level", "education"))
            gender_col = find_col(list(dataset.columns), ("gender", "sex"))
            if salary_col:
                dataset[salary_col] = pd.to_numeric(dataset[salary_col], errors="coerce")
                salary_data = dataset.dropna(subset=[salary_col]).copy()
                salary_data = salary_data.dropna(subset=[salary_col])
                st.markdown("#### Salary distribution")
                st.plotly_chart(px.histogram(salary_data, x=salary_col, nbins=35, title="Salary distribution", color_discrete_sequence=["#5875e8"]), use_container_width=True)
                if experience_col:
                    scatter_data = dataset[[experience_col, salary_col]].copy()
                    scatter_data[experience_col] = pd.to_numeric(scatter_data[experience_col], errors="coerce")
                    scatter_data[salary_col] = pd.to_numeric(scatter_data[salary_col], errors="coerce")
                    scatter_data = scatter_data.dropna()
                    st.markdown("#### Experience vs. salary")
                    try:
                        fig = px.scatter(scatter_data, x=experience_col, y=salary_col, trendline="ols", title="Years of experience vs. salary", opacity=0.7, color_discrete_sequence=["#31a88b"])
                    except Exception:
                        fig = px.scatter(scatter_data, x=experience_col, y=salary_col, title="Years of experience vs. salary", opacity=0.7)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Experience vs. salary chart needs a recognizable experience column.")
                if education_col or gender_col:
                    dims = [c for c in (education_col, gender_col) if c]
                    mean_salary = dataset.groupby(dims, dropna=False)[salary_col].mean().reset_index()
                    st.markdown("#### Average salary by education and gender")
                    if len(dims) == 2:
                        fig = px.bar(mean_salary, x=dims[0], y=salary_col, color=dims[1], barmode="group", title="Average salary by education level and gender", color_discrete_sequence=px.colors.qualitative.Safe)
                    else:
                        fig = px.bar(mean_salary, x=dims[0], y=salary_col, title=f"Average salary by {dims[0]}")
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Average salary grouping needs an education or gender column.")
            else:
                st.info("Salary charts need a column named Salary, Annual Salary, Salary USD, or Income.")
            with st.expander("Preview dataset"):
                st.dataframe(dataset.head(500), use_container_width=True)


if __name__ == "__main__":
    main()
