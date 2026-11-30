 🛒 Retail Pulse AI – Sales Forecasting System

#📌 Overview
Retail Pulse AI is a machine learning-based project that analyzes historical retail sales data and predicts future sales. It helps understand sales patterns, identify trends, and support better business decisions.

#⚙️ How It Works

The project follows these main steps:

1. Data Collection: Uses historical retail sales data containing store, department, date, and weekly sales information.
2. Data Preprocessing: Cleans the dataset, handles missing values, and prepares data for analysis.
3. Exploratory Data Analysis (EDA): Analyzes sales patterns and visualizes trends using charts and graphs.
4. Model Training: Trains and compares three forecasting models:
   - SARIMA
   - ARIMA
   - XGBoost
5. Sales Prediction: Uses trained models to forecast future retail sales.
6. Dashboard: Streamlit provides an interactive dashboard to visualize sales trends and forecasting results.

 🛠️ Technologies Used
- Python
- Pandas & NumPy
- Matplotlib
- Scikit-learn
- Statsmodels
- XGBoost
- Streamlit

#📊 Models Used
- **ARIMA:** Forecasts future sales using historical time-series patterns.
- **SARIMA:** Captures trends and seasonal patterns in sales.
- **XGBoost:** Uses machine learning to predict sales based on historical and date-related features.

#🚀 Run Locally

1. Clone the repository:
   ```bash
   git clone https://github.com/Vashuchoudhary001/Retail-Pulse-AI.git
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the Streamlit application:
   ```bash
   streamlit run app.py
   ```

#🎯 Project Objective
To use machine learning and time-series forecasting techniques to analyze historical retail sales and predict future sales through an interactive dashboard.

---
Developed as a Machine Learning Project.
