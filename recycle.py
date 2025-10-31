import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error,r2_score
import joblib
import os

csv_path = "Clean_OECD_Municipal_Waste.csv"
output_dir= "outputs_powerbi"

os.makedirs(output_dir, exist_ok= True)

#Load and clean data

def load_data():
    df = pd.read_csv(csv_path)
    #to know about outliers
    outliers= df[df["OBS_VALUE"]>100000]
    print("Number of outliers:", len(outliers))
    print(outliers[["Reference area", "TIME_PERIOD", "OBS_VALUE"]])
    print("Skewed of OBS_VALUE:", df["OBS_VALUE"].skew())

    df["LOG_OBS_VALUE"]= np.log1p(df["OBS_VALUE"])
    print("Skew after log:", df["LOG_OBS_VALUE"].skew())

    return df, outliers

#Preprocess data
def preprocess_data(df):
    #applying One-hot encode for categorical columns and scale only year
    df_encoded = pd.get_dummies(df[["Reference area", "Measure","OBS_STATUS"]], drop_first=True)
    scaler = MinMaxScaler()
    df["Year_Scaled"]= scaler.fit_transform(df[["TIME_PERIOD"]])

    #Combine features for model and split data
    X = pd.concat([df["Year_Scaled"],df_encoded],axis=1)
    y = df["LOG_OBS_VALUE"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size= 0.2, random_state=42)
    return X_train, X_test, y_train, y_test, X, df

#Train models(Random Forest Regressor, Gradient Boosting Regressor)
def train_model(X_train, y_train, X_test, y_test):
    #Random Forest
    rf= RandomForestRegressor(random_state=42)
    rf_param= {'n_estimators':[100, 200],
               'max_depth': [None, 10, 20],
               'min_samples_split':[2, 5],
               'min_samples_leaf':[1, 2]
               }
    
    grid_search_rf = GridSearchCV(rf,rf_param, cv=5, scoring= 'neg_root_mean_squared_error',n_jobs=-1)
    grid_search_rf.fit(X_train, y_train)
    best_rf= grid_search_rf.best_estimator_

    #make prediction and evaluate 
    y_pred_rf = best_rf.predict(X_test)
    rmse_rf= np.sqrt(mean_squared_error(y_test,y_pred_rf))

    print(grid_search_rf.best_params_)
    print(f"RMSE of Random Forest:{rmse_rf: .3f}")

    r2_rf = r2_score(y_test, y_pred_rf)
    print(f"R^2 of Random Forest:{r2_rf: .3f}")
    
    #GradientBoostingRegressor
    gb = GradientBoostingRegressor(random_state=42)
    #Define parameter grid
    gb_param = {'n_estimators':[200, 300,400],
                'learning_rate': [0.05,0.1],
                'max_depth': [5, 7, 10],
                'subsample': [0.8,1.0]
                }
    grid_search_gb = GridSearchCV(estimator=gb, param_grid=gb_param,cv=5, scoring='neg_root_mean_squared_error',n_jobs=-1)
    grid_search_gb.fit(X_train, y_train)
    best_gb = grid_search_gb.best_estimator_
    
    #make prediction and evaluation
    y_pred_gb = best_gb.predict(X_test)
    rmse_gb= np.sqrt(mean_squared_error(y_test, y_pred_gb))
    print(grid_search_gb.best_params_)
    print(f"RMSE Of Gradient Boosting:{rmse_gb:3f}")

    r2_gb= r2_score(y_test,y_pred_gb)
    print(f"R^2 of Gradient Boosting: {r2_gb :3f}")

    return best_rf, best_gb, y_pred_rf, y_test

# prediction using original value
def convert_value_from_log(y_pred_rf, y_test):

    y_pred_rf_original = np.expm1(y_pred_rf)
    y_test_original = np.expm1(y_test)
    rmse_rf_original =np.sqrt(mean_squared_error(y_test_original, y_pred_rf_original))
    r2_rf_original= r2_score(y_test_original, y_pred_rf_original)
    print(f"RMSE of Random Forest(tons): {rmse_rf_original: .3f}")
    print(f"R^2 of Random Forest(tons): {r2_rf_original: 3f}")

    mean_production = np.mean(y_test_original)
    print(f"Mean Production(tons): {mean_production}")
    relative_error = rmse_rf_original/mean_production
    print(f"Relative RMSE:{relative_error}")

    return y_pred_rf_original, y_test_original, mean_production, relative_error 

# Export prediction for Power BI

def generate_powerbi_output(df, model, X, output_dir):

    df["RF_Predicted_Tons"] = np.expm1(model.predict(X))
    df["Total_Predicted_Waste"] = df.groupby(["Reference area", "TIME_PERIOD"])["RF_Predicted_Tons"].transform("sum")
    #Recycling efficiency(specific to recovery Operation)
    df["Recycling_Efficiency"]= np.where(df["Measure"].isin(["Recycling", "Composting", "Incineration with energy recovery", "Other recovery"]),
                                         df["RF_Predicted_Tons"]/df["Total_Predicted_Waste"], np.nan)
                                         
    #Disposal Operation
    df["Disposal_Efficiency"] = np.where(df["Measure"].isin(["Landfill", "Incineration without energy recovery","Other disposal"]),
                                         df["RF_Predicted_Tons"]/ df["Total_Predicted_Waste"], np.nan)
    # Percentage of each measure per country year
    df["Waste_Type_Percent"] = df["RF_Predicted_Tons"] / df["Total_Predicted_Waste"]
    output_path = os.path.join(output_dir,"OECD_Random_Forest_Predictions_PowerBI.csv")
    df.to_csv(output_path, index=False)
    print(f"\nPower BI file saved to {output_path}")

def create_new_data_csv():
    data = {
        "Reference area": ["Colombia", "Colombia", "Colombia", "Iceland", "Iceland", "Iceland"],
        "Measure": [
            "Recycling",
            "Composting",
            "Landfill",
            "Waste from households",
            "Other municipal waste",
            "Incineration with energy recovery"
        ],
        "Unit of measure": ["Tonnes"] * 6,
        "TIME_PERIOD": [2025, 2025, 2025, 2027, 2027, 2027],
        "OBS_VALUE": [None] * 6,
        "OBS_STATUS": ["A"] * 6
    }

    df = pd.DataFrame(data)
    df.to_csv("new_data.csv", index=False)
    print("new_data.csv created successfully.")

def predict_new_data(new_df_path):
    #Load saved model, scaler and feature columns

    model = joblib.load("rf_model.pkl")
    scaler = joblib.load("scaler.pkl")
    feature_columns = joblib.load("feature_columns.pkl")

    #Load new data
    new_df = pd.read_csv(new_df_path)
    #preprocess new data
    new_df["Year_Scaled"] = scaler.transform(new_df[["TIME_PERIOD"]])
    new_encoded = pd.get_dummies(new_df[["Reference area", "Measure", "OBS_STATUS"]], drop_first = True)
    
    #align columns with training features

    for col in feature_columns:
        if col not in new_encoded.columns:
            new_encoded[col] = 0
    new_encoded = new_encoded.reindex(columns=[col for col in feature_columns if col != "Year_Scaled"], fill_value=0)

    # Final feature matrix

    X_new = pd.concat([new_df["Year_Scaled"], new_encoded],axis = 1)
    #convert and predict from log value
    new_df["Predicted_Tons"] = np.expm1(model.predict(X_new))

    #calculate total and percent
    new_df["Total_Predicted_Waste"] = new_df.groupby(["Reference area", "TIME_PERIOD"])["Predicted_Tons"].transform("sum")
    new_df["Waste_Type_Percent"] = new_df["Predicted_Tons"] / new_df["Total_Predicted_Waste"]

    return new_df

# run function

def run_code():
    print("Script started running..")
    df, outliers= load_data()
    print("\n Preprocessing data..")
    X_train, X_test, y_train, y_test,X_full, df = preprocess_data(df)
    print("\Training models..")
    best_rf, best_gb, y_pred_rf, y_test = train_model(X_train, y_train, X_test, y_test)
    print("\nEvaluating prediction..")    
    y_pred_rf_original, y_test_original, mean_production, relative_error = convert_value_from_log(y_pred_rf, y_test)
    generate_powerbi_output(df, best_rf, X_full, output_dir)

    #for streamit app save model and scaler
    joblib.dump(best_rf, "rf_model.pkl")
    print("Random Forest model saved for Streamlit.")

    scaler= MinMaxScaler()
    full_years = pd.DataFrame({"TIME_PERIOD": list(range(2000, 2030))})
    scaler.fit(full_years[["TIME_PERIOD"]])
    joblib.dump(scaler,"scaler.pkl")
    print("Scaler saved for Streamlit.")

    #Save feature columns for Streamlit
    feature_columns = X_full.columns.tolist()
    joblib.dump(feature_columns,"feature_columns.pkl")
    print("Feature columns saved for streamlit.")

    create_new_data_csv()

    #Test prediction on new data
    future_df = predict_new_data("new_data.csv")
    print(future_df[["Reference area", "Measure", "TIME_PERIOD", "Predicted_Tons", "Waste_Type_Percent"]])

if __name__ == "__main__":
    run_code()


















