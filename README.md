# Municipal Waste Forecasting using Machine Learning with Streamlit and Power BI

## Project Overview
This project applies machine learning techniques to forecast municipal waste quantities across OECD countries using historical data. By building a structured pipeline - from data preprocessing and model training to interactive visualization - the Random  Forest model achieved high accuracy on historical data. The integration of Streamlit and Power BI dashboards enhances accessibility, allowing users to explore waste trends by country, year, and treatment type. While the model performs well on historical data, forecasting future waste remains a challenge.

## Objectives
- Build a machine learning pipeline to predict municipal waste quantities
- Evaluate model performance using RMSE, R², and relative RMSE
- Developed an interactive Streamlit app for data exploration
- Designed a Power BI dashboard to visualize waste trends and efficiency

## Data Exploration
Exploratory Data Analysis (EDA) was conducted in a Jupyter Notebook, where:
- Specific countries, time period and log_status were selected for focused analysis
- Outliers were identified and handled
- The target variable was log-transformed to reduce skewness
- Categorical features were one-hot encoded

## Tools & Technologies
- Jupyter Notebook
- Python
- Streamlit
- Power BI

## How to Run
- Clone the repository
- Run recycle.py to train the model and generate predictions
- For streamlit dashboard: streamlit run app.py
- Open Power BI and import the CSV from Outputs_powerbi

