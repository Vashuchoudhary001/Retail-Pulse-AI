
import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# pge
st.set_page_config(
    page_title="Retail Pulse AI",
    page_icon="📈",
    layout="wide"
)


st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #080D19, #111C30);
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #101827;
}

h1, h2, h3 {
    color: #FFFFFF;
}

[data-testid="stMetric"] {
    background: #172438;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #263B55;
}

[data-testid="stMetricLabel"] {
    color: #AAB8CC;
}

[data-testid="stMetricValue"] {
    color: #FFFFFF;
}

div[data-testid="stPlotlyChart"] {
    background-color: #101827;
    border-radius: 12px;
    padding: 8px;
}

</style>
""", unsafe_allow_html=True)
#project file load

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def load_csv(path):
    full_path = os.path.join(BASE_DIR, path)

    if os.path.exists(full_path):
        return pd.read_csv(full_path)

    return None


historical_data = load_csv("data/train.csv.zip")

comparison = load_csv("reports/model_comparison.csv")

test_results = load_csv("reports/test_predictions.csv")

future_forecast = load_csv("reports/future_4_week_forecast.csv")

importance = load_csv("reports/feature_importance.csv")


# Load saved models

@st.cache_resource
def load_models():

    xgb_path = os.path.join(
        BASE_DIR, "models/xgboost_model.pkl"
    )

    sarima_path = os.path.join(
        BASE_DIR, "models/sarima_model.pkl"
    )

    xgb_model = None
    sarima_model = None

    if os.path.exists(xgb_path):
        xgb_model = joblib.load(xgb_path)

    if os.path.exists(sarima_path):
        from statsmodels.tsa.statespace.sarimax import SARIMAXResults
        sarima_model = SARIMAXResults.load(sarima_path)

    return xgb_model, sarima_model


try:
    xgb_model, sarima_model = load_models()
    model_status = True
except Exception as e:
    xgb_model, sarima_model = None, None
    model_status = False
    st.warning(f"Model loading issue: {e}")


#historical data is prepared

if historical_data is not None:

    historical_data["Date"] = pd.to_datetime(
        historical_data["Date"]
    )

    weekly_sales = (
        historical_data.groupby("Date")["Weekly_Sales"]
        .sum()
        .reset_index()
        .sort_values("Date")
    )

    total_sales = historical_data["Weekly_Sales"].sum()
    total_stores = historical_data["Store"].nunique()
    total_weeks = weekly_sales.shape[0]

else:
    weekly_sales = pd.DataFrame()
    total_sales = 0
    total_stores = 0
    total_weeks = 0


#sidebar navigation

st.sidebar.title("📈 Retail Pulse AI")

st.sidebar.markdown(
    "### Weekly Sales Intelligence"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Sales Analysis",
        "Model Performance",
        "Prediction Analysis",
        "Future Forecast",
        "Feature Importance"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    "AI-powered retail sales forecasting "
    "using SARIMA and XGBoost."
)


#dahboard header

st.title("📈 Retail Pulse AI")

st.markdown(
    "### Smart Retail Sales Forecasting Dashboard"
)

st.caption(
    "Historical Analysis | Machine Learning | Future Predictions"
)

st.markdown("---")



#page overview
if page == "Overview":

    st.subheader("Business Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Sales",
        f"${total_sales / 1_000_000_000:.2f}B"
    )

    col2.metric(
        "Total Stores",
        f"{total_stores}"
    )

    col3.metric(
        "Total Weeks",
        f"{total_weeks}"
    )

    col4.metric(
        "Models Trained",
        "2" if model_status else "Check models"
    )

    st.markdown("---")

    st.subheader("Historical Weekly Sales")

    if not weekly_sales.empty:

        fig = px.area(
            weekly_sales,
            x="Date",
            y="Weekly_Sales",
            title="Weekly Retail Sales Trend"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#101827",
            plot_bgcolor="#101827"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Dataset Preview")

    if historical_data is not None:
        st.dataframe(
            historical_data.head(10),
            use_container_width=True
        )


#sale analysics 

elif page == "Sales Analysis":

    st.subheader("Sales Analysis")

    if not historical_data.empty:

        st.write("Explore sales by date, holiday status, and individual stores.")

        # 1. Store Selection
        store_list = sorted(historical_data["Store"].unique())

        selected_store = st.selectbox(
            "Select a Store",
            store_list
        )

        #  Filter selected store data
        selected_data = historical_data[
            historical_data["Store"] == selected_store
        ].copy()

        #  Store Total Sales
        total_store_sales = selected_data["Weekly_Sales"].sum()

        st.metric(
            label=f"Total Sales - Store {selected_store}",
            value=f"${total_store_sales:,.2f}"
        )

        #  Weekly Sales Trend
        weekly_store_sales = (
            selected_data.groupby("Date")["Weekly_Sales"]
            .sum()
            .reset_index()
            .sort_values("Date")
        )

        fig_store = px.line(
            weekly_store_sales,
            x="Date",
            y="Weekly_Sales",
            title=f"Weekly Sales Trend - Store {selected_store}",
            markers=True
        )

        fig_store.update_layout(template="plotly_dark")

        st.plotly_chart(fig_store, use_container_width=True)

        st.markdown("---")

        #  Holiday vs Non-Holiday Analysis
        holiday_sales = (
            historical_data.groupby("IsHoliday")["Weekly_Sales"]
            .mean()
            .reset_index()
        )

        holiday_sales["Category"] = holiday_sales["IsHoliday"].map({
            True: "Holiday",
            False: "Non-Holiday",
            1: "Holiday",
            0: "Non-Holiday"
        })

        fig = px.bar(
            holiday_sales,
            x="Category",
            y="Weekly_Sales",
            title="Average Sales: Holiday vs Non-Holiday",
            color="Category"
        )

        fig.update_layout(template="plotly_dark")

        st.plotly_chart(fig, use_container_width=True)

        #  All Store Comparison
        store_sales = (
            historical_data.groupby("Store")["Weekly_Sales"]
            .sum()
            .reset_index()
            .sort_values("Weekly_Sales", ascending=False)
        )

        fig2 = px.bar(
            store_sales,
            x="Store",
            y="Weekly_Sales",
            title="Total Sales by Store"
        )

        fig2.update_layout(template="plotly_dark")

        st.plotly_chart(fig2, use_container_width=True)

    else:
        st.warning("Historical dataset not found.")



#perfromancen page
elif page == "Model Performance":

    st.subheader("SARIMA vs XGBoost")

    if comparison is not None:

        st.write("Saved Model Evaluation Results")

        st.dataframe(
            comparison,
            use_container_width=True
        )

        numeric_columns = comparison.select_dtypes(
            include=np.number
        ).columns.tolist()

        if numeric_columns:

            st.write("Model Metric Comparison")

            metric = st.selectbox(
                "Select Metric",
                numeric_columns
            )

            fig = px.bar(
                comparison,
                x=comparison.columns[0],
                y=metric,
                color=comparison.columns[0],
                title=f"Model Comparison - {metric}"
            )

            fig.update_layout(template="plotly_dark")

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    else:
        st.warning("Model comparison report not found.")


#prediction analyics page

elif page == "Prediction Analysis":

    st.subheader("Actual vs Predicted Sales")

    if test_results is not None:

        date_column = test_results.columns[0]

        test_results[date_column] = pd.to_datetime(
            test_results[date_column],
            errors="coerce"
        )

        fig = go.Figure()

        for column in [
            "Actual",
            "SARIMA_Predicted",
            "XGBoost_Predicted"
        ]:

            if column in test_results.columns:

                fig.add_trace(
                    go.Scatter(
                        x=test_results[date_column],
                        y=test_results[column],
                        mode="lines+markers",
                        name=column
                    )
                )

        fig.update_layout(
            title="Actual vs Predicted Weekly Sales",
            template="plotly_dark",
            xaxis_title="Date",
            yaxis_title="Weekly Sales"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            test_results,
            use_container_width=True
        )

    else:
        st.warning("Test prediction file not found.")


#future forcast page

elif page == "Future Forecast":

    st.subheader("Future Sales Forecast")

    if future_forecast is not None:

        st.write("Four-Week Sales Forecast")

        st.dataframe(
            future_forecast,
            use_container_width=True
        )

        numeric_columns = future_forecast.select_dtypes(
            include=np.number
        ).columns.tolist()

        if numeric_columns:

            fig = px.line(
                future_forecast,
                y=numeric_columns,
                markers=True,
                title="Future Sales Predictions"
            )

            fig.update_layout(
                template="plotly_dark",
                xaxis_title="Forecast Week",
                yaxis_title="Predicted Sales"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    else:
        st.warning("Future forecast report not found.")


#featuure imp page

elif page == "Feature Importance":

    st.subheader("XGBoost Feature Importance")

    if importance is not None:

        st.dataframe(
            importance,
            use_container_width=True
        )

        numeric_columns = importance.select_dtypes(
            include=np.number
        ).columns.tolist()

        if numeric_columns:

            feature_column = importance.columns[0]
            importance_column = numeric_columns[-1]

            fig = px.bar(
                importance.sort_values(
                    importance_column,
                    ascending=True
                ),
                x=importance_column,
                y=feature_column,
                orientation="h",
                title="Most Important Features"
            )

            fig.update_layout(template="plotly_dark")

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    else:
        st.warning("Feature importance report not found.")


#footer

st.markdown("---")

st.markdown(
    "<center>Retail Pulse AI | Time Series Forecasting "
    "Project | Built with Python & Streamlit</center>",
    unsafe_allow_html=True
)
