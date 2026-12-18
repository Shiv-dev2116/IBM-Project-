"""Interactive Streamlit Dashboard for the Indian Urban House Price Prediction System."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import (
    BEST_MODEL_PATH,
    CLEANING_REPORT_PATH,
    MODEL_COMPARISON_PATH,
    MODEL_METADATA_PATH,
    PLOTS_DIR,
    TARGET_COLUMN,
)

import matplotlib.pyplot as plt
from src.data_pipeline import clean_housing_data, load_datasets
from src.eda import (
    compute_eda_summary,
    create_area_vs_price_figure,
    create_bhk_price_figure,
    create_city_price_figure,
    create_correlation_heatmap_figure,
    create_price_distribution_figure,
    create_property_type_figure,
)
from src.predictor import load_model_and_metadata, predict_house_price
from src.train import run_full_training_pipeline

st.set_page_config(
    page_title="Indian Urban House Price Prediction",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #0f766e 100%);
        padding: 1.6rem 2rem;
        border-radius: 14px;
        color: #ffffff;
        margin-bottom: 1.4rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
        color: #ffffff;
    }
    .hero-banner p {
        margin: 0.45rem 0 0 0;
        font-size: 1rem;
        color: #cbd5e1;
    }
    .prediction-card {
        background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
        border: 1.5px solid #10b981;
        border-radius: 14px;
        padding: 1.5rem;
        text-align: center;
        margin-top: 0.5rem;
    }
    .prediction-label {
        font-size: 0.95rem;
        font-weight: 600;
        color: #065f46;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .prediction-value {
        font-size: 2.5rem;
        font-weight: 800;
        color: #064e3b;
        margin: 0.25rem 0;
    }
    .prediction-sub {
        font-size: 0.95rem;
        color: #047857;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_trained_artifacts():
    """Load trained Joblib pipeline and metadata JSON (training automatically if missing)."""
    if not BEST_MODEL_PATH.exists() or not MODEL_METADATA_PATH.exists():
        run_full_training_pipeline()
    return load_model_and_metadata()


@st.cache_data
def get_cleaned_dataset() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and clean train.csv and test.csv from dataset folder."""
    raw_train, raw_test = load_datasets()
    train_clean, _ = clean_housing_data(raw_train, dataset_name="train.csv", is_training=True)
    test_clean, _ = clean_housing_data(raw_test, dataset_name="test.csv", is_training=False)
    full_clean = pd.concat([train_clean, test_clean], ignore_index=True)
    return train_clean, test_clean, full_clean


def render_sidebar(metadata: dict) -> None:
    """Render sidebar with project summary, best model KPIs, and retrain button."""
    st.sidebar.header("Project Overview")
    st.sidebar.markdown(
        f"""
        - **Dataset Rows:** {metadata['total_rows']:,}
        - **Train Split:** {metadata['train_rows']:,} rows (`train.csv`)
        - **Test Split:** {metadata['test_rows']:,} rows (`test.csv`)
        - **Best Model:** `{metadata['best_model_name']}`
        """
    )

    best_row = next(
        (m for m in metadata["model_metrics"] if m["Model"] == metadata["best_model_name"]),
        metadata["model_metrics"][0],
    )
    st.sidebar.metric("Test R² Score", f"{best_row['R2_Score']:.4f}")
    st.sidebar.metric("Test MAE", f"₹ {best_row['MAE_Lakhs']:.2f} L")
    st.sidebar.metric("Test RMSE", f"₹ {best_row['RMSE_Lakhs']:.2f} L")

    st.sidebar.divider()
    if st.sidebar.button("Retrain All Models", width="stretch"):
        with st.spinner("Running data cleaning, EDA, and model training..."):
            run_full_training_pipeline()
        st.cache_resource.clear()
        st.cache_data.clear()
        st.success("Models retrained and saved with Joblib!")
        st.rerun()


def render_prediction_tab(pipeline, metadata: dict) -> None:
    """Render the interactive house price prediction form and result card."""
    cat_opts = metadata["categorical_options"]
    num_ranges = metadata["numerical_ranges"]

    st.subheader("Property Configuration")
    st.caption(
        "Fill in property details below using the dataset's actual attributes to predict the market price in INR Lakhs."
    )

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            city = st.selectbox("City", options=cat_opts["City"], index=0)
            locality_type = st.selectbox("Locality Type", options=cat_opts["Locality_Type"], index=0)
            property_type = st.selectbox("Property Type", options=cat_opts["Property_Type"], index=0)
            furnishing_status = st.selectbox(
                "Furnishing Status", options=cat_opts["Furnishing_Status"], index=0
            )

        with col2:
            bhk = st.selectbox(
                "BHK (Bedrooms)",
                options=list(range(int(num_ranges["BHK"]["min"]), int(num_ranges["BHK"]["max"]) + 1)),
                index=min(2, int(num_ranges["BHK"]["max"] - num_ranges["BHK"]["min"])),
            )
            bathrooms = st.selectbox(
                "Bathrooms",
                options=list(
                    range(
                        int(num_ranges["Bathrooms"]["min"]),
                        int(num_ranges["Bathrooms"]["max"]) + 1,
                    )
                ),
                index=min(2, int(num_ranges["Bathrooms"]["max"] - num_ranges["Bathrooms"]["min"])),
            )
            super_area = st.number_input(
                "Super Area (Sq.Ft.)",
                min_value=int(num_ranges["Super_Area_SqFt"]["min"]),
                max_value=int(num_ranges["Super_Area_SqFt"]["max"]),
                value=int(num_ranges["Super_Area_SqFt"]["median"]),
                step=25,
            )
            default_carpet = min(int(round(super_area * 0.78)), super_area)
            carpet_area = st.number_input(
                "Carpet Area (Sq.Ft.)",
                min_value=int(num_ranges["Carpet_Area_SqFt"]["min"]),
                max_value=int(num_ranges["Carpet_Area_SqFt"]["max"]),
                value=max(int(num_ranges["Carpet_Area_SqFt"]["min"]), default_carpet),
                step=20,
            )

        with col3:
            total_floors = st.slider(
                "Total Floors in Building",
                min_value=int(num_ranges["Total_Floors"]["min"]),
                max_value=int(num_ranges["Total_Floors"]["max"]),
                value=int(num_ranges["Total_Floors"]["median"]),
            )
            floor_max = min(int(num_ranges["Floor_Number"]["max"]), total_floors)
            floor_min = min(int(num_ranges["Floor_Number"]["min"]), floor_max)
            floor_number = st.slider(
                "Property Floor Number",
                min_value=floor_min,
                max_value=max(floor_min, floor_max),
                value=min(int(num_ranges["Floor_Number"]["median"]), max(floor_min, floor_max)),
            )
            age_of_property = st.slider(
                "Age of Property (Years)",
                min_value=int(num_ranges["Age_of_Property"]["min"]),
                max_value=int(num_ranges["Age_of_Property"]["max"]),
                value=int(num_ranges["Age_of_Property"]["median"]),
            )
            parking = st.selectbox(
                "Parking Spaces",
                options=list(
                    range(int(num_ranges["Parking"]["min"]), int(num_ranges["Parking"]["max"]) + 1)
                ),
                index=1,
            )

        st.markdown("##### Connectivity & Amenities")
        col_a, col_b, col_c, col_d = st.columns(4)
        with col_a:
            dist_metro = st.slider(
                "Distance to Metro (km)",
                min_value=float(num_ranges["Distance_to_Metro_km"]["min"]),
                max_value=float(num_ranges["Distance_to_Metro_km"]["max"]),
                value=round(float(num_ranges["Distance_to_Metro_km"]["median"]), 1),
                step=0.5,
            )
        with col_b:
            dist_center = st.slider(
                "Distance to City Center (km)",
                min_value=float(num_ranges["Distance_to_City_Center_km"]["min"]),
                max_value=float(num_ranges["Distance_to_City_Center_km"]["max"]),
                value=round(float(num_ranges["Distance_to_City_Center_km"]["median"]), 1),
                step=0.5,
            )
        with col_c:
            lift_available = st.selectbox(
                "Lift Available",
                options=[1, 0],
                format_func=lambda x: "Yes" if x == 1 else "No",
            )
        with col_d:
            gated_community = st.selectbox(
                "Gated Community",
                options=[1, 0],
                format_func=lambda x: "Yes" if x == 1 else "No",
            )

        submitted = st.form_submit_button(
            "Predict House Price", type="primary", width="stretch"
        )

    if carpet_area > super_area:
        st.warning(
            "Carpet Area is larger than Super Area; the prediction still runs, though typically Carpet Area ≤ Super Area."
        )

    if submitted:
        user_inputs = {
            "City": city,
            "Locality_Type": locality_type,
            "Property_Type": property_type,
            "Furnishing_Status": furnishing_status,
            "Distance_to_Metro_km": float(dist_metro),
            "Distance_to_City_Center_km": float(dist_center),
            "BHK": int(bhk),
            "Bathrooms": int(bathrooms),
            "Super_Area_SqFt": float(super_area),
            "Carpet_Area_SqFt": float(carpet_area),
            "Floor_Number": int(floor_number),
            "Total_Floors": int(total_floors),
            "Age_of_Property": int(age_of_property),
            "Parking": int(parking),
            "Lift_Available": int(lift_available),
            "Gated_Community": int(gated_community),
        }

        predicted_lakhs = predict_house_price(pipeline, user_inputs)
        price_in_inr = predicted_lakhs * 100_000
        price_per_sqft = price_in_inr / max(super_area, 1)
        crores = predicted_lakhs / 100.0

        st.markdown(
            f"""
            <div class="prediction-card">
                <div class="prediction-label">Estimated Market Price ({metadata['best_model_name']})</div>
                <div class="prediction-value">₹ {predicted_lakhs:,.2f} Lakhs</div>
                <div class="prediction-sub">
                    Approx. ₹ {crores:.2f} Crores &nbsp;|&nbsp; ₹ {price_per_sqft:,.0f} / Sq.Ft. (Super Area)
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Market benchmark comparison from dataset
        bench_key = f"{city}|{locality_type}"
        bench = metadata.get("city_locality_benchmarks", {}).get(bench_key)
        city_avg_sqft = metadata.get("city_avg_price_per_sqft", {}).get(city)

        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Price", f"₹ {predicted_lakhs:.2f} L")
        if bench:
            delta_vs_avg = predicted_lakhs - bench["mean_lakhs"]
            m2.metric(
                f"{city} ({locality_type}) Avg",
                f"₹ {bench['mean_lakhs']:.2f} L",
                delta=f"{delta_vs_avg:+.2f} L vs segment avg",
            )
        if city_avg_sqft:
            m3.metric(
                f"{city} Avg Rate / Sq.Ft.",
                f"₹ {city_avg_sqft:,.0f}",
                delta=f"{price_per_sqft - city_avg_sqft:+,.0f} vs city avg",
            )


def render_model_performance_tab(metadata: dict) -> None:
    """Display ML model evaluation metrics, comparison charts, and feature importance."""
    st.subheader("Regression Model Comparison")
    comparison_df = (
        pd.read_csv(MODEL_COMPARISON_PATH)
        if MODEL_COMPARISON_PATH.exists()
        else pd.DataFrame(metadata["model_metrics"])
    )

    best_name = metadata["best_model_name"]
    st.success(
        f"Selected Best Model: **{best_name}** (saved to `models/best_house_price_model.joblib`)"
    )

    st.dataframe(
        comparison_df.style.highlight_max(
            subset=["R2_Score", "CV_R2_Mean"],
            props="background-color: #d1fae5; color: #064e3b; font-weight: 700;",
        )
        .highlight_min(
            subset=["MAE_Lakhs", "RMSE_Lakhs"],
            props="background-color: #d1fae5; color: #064e3b; font-weight: 700;",
        )
        .format(
            {
                "R2_Score": "{:.4f}",
                "MAE_Lakhs": "₹ {:.2f}",
                "RMSE_Lakhs": "₹ {:.2f}",
                "CV_R2_Mean": "{:.4f}",
                "CV_R2_Std": "{:.4f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    comp_plot = PLOTS_DIR / "model_comparison.png"
    if comp_plot.exists():
        st.image(str(comp_plot), caption="Model Performance Comparison (R², MAE, RMSE)", width="stretch")

    col_left, col_right = st.columns(2)
    actual_pred_plot = PLOTS_DIR / "actual_vs_predicted.png"
    feat_imp_plot = PLOTS_DIR / "feature_importance.png"

    with col_left:
        if actual_pred_plot.exists():
            st.image(
                str(actual_pred_plot),
                caption=f"Actual vs Predicted & Residuals ({best_name})",
                width="stretch",
            )
    with col_right:
        if feat_imp_plot.exists():
            st.image(
                str(feat_imp_plot),
                caption=f"Top Feature Importances ({best_name})",
                width="stretch",
            )


def render_figure(fig) -> None:
    """Display a Matplotlib figure in Streamlit and close it to free memory."""
    st.pyplot(fig)
    plt.close(fig)


def render_eda_tab(train_df: pd.DataFrame, test_df: pd.DataFrame, full_df: pd.DataFrame) -> None:
    """Display interactive EDA insights, data cleaning report, and visualizations."""
    st.subheader("Exploratory Data Analysis (EDA)")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Properties", f"{len(full_df):,}")
    c2.metric("Cities Covered", f"{full_df['City'].nunique()}")
    c3.metric("Median Price", f"₹ {full_df[TARGET_COLUMN].median():.2f} L")
    c4.metric("Mean Price", f"₹ {full_df[TARGET_COLUMN].mean():.2f} L")

    # Optional City filter for interactive EDA exploration
    selected_cities = st.multiselect(
        "Filter EDA Visualizations by City",
        options=sorted(full_df["City"].unique().tolist()),
        default=sorted(full_df["City"].unique().tolist()),
    )
    filtered_df = full_df[full_df["City"].isin(selected_cities)] if selected_cities else full_df

    eda_summary = compute_eda_summary(filtered_df)

    vis_tab1, vis_tab2, vis_tab3, vis_tab4, vis_tab5 = st.tabs(
        [
            "By City",
            "By Property Type",
            "By Area & Price Dist.",
            "By BHK",
            "Correlation Heatmap",
        ]
    )

    with vis_tab1:
        render_figure(create_city_price_figure(filtered_df))
        st.dataframe(eda_summary["city_stats"], width="stretch")

    with vis_tab2:
        render_figure(create_property_type_figure(filtered_df))
        st.dataframe(eda_summary["property_stats"], width="stretch")

    with vis_tab3:
        render_figure(create_area_vs_price_figure(filtered_df))
        render_figure(create_price_distribution_figure(filtered_df))

    with vis_tab4:
        render_figure(create_bhk_price_figure(filtered_df))
        st.dataframe(eda_summary["bhk_stats"], width="stretch")

    with vis_tab5:
        render_figure(create_correlation_heatmap_figure(filtered_df))

    with st.expander("Data Cleaning & Train/Test Split Summary"):
        if CLEANING_REPORT_PATH.exists():
            report = json.loads(CLEANING_REPORT_PATH.read_text(encoding="utf-8"))
            st.json(report)
        st.markdown("**Sample Rows (`train.csv`)**")
        st.dataframe(train_df.head(10), width="stretch")
        st.markdown("**Sample Rows (`test.csv`)**")
        st.dataframe(test_df.head(10), width="stretch")


def main() -> None:
    """Launch the Streamlit House Price Prediction dashboard."""
    st.markdown(
        """
        <div class="hero-banner">
            <h1>🏠 Indian Urban House Price Prediction System</h1>
            <p>End-to-End Machine Learning Dashboard • Linear Regression, Decision Tree & Random Forest</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    pipeline, metadata = get_trained_artifacts()
    train_df, test_df, full_df = get_cleaned_dataset()

    render_sidebar(metadata)

    tab_predict, tab_models, tab_eda = st.tabs(
        ["🔮 Predict House Price", "📊 Model Performance", "📈 EDA & Insights"]
    )

    with tab_predict:
        render_prediction_tab(pipeline, metadata)
    with tab_models:
        render_model_performance_tab(metadata)
    with tab_eda:
        render_eda_tab(train_df, test_df, full_df)


if __name__ == "__main__":
    main()
