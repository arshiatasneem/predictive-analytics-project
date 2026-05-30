# Predictive Analytics Using Historical Data (End-to-End Notebook & Documentation)

This repository contains a complete, production-ready implementation of a supervised machine learning pipeline for time-series Predictive Analytics and Trend Forecasting. It includes the comprehensive Python codebase, automated feature engineering loops, performance metrics validation, and strategic forecasting applications.

---

## 🗂️ 1. Project Repository Structure
To structure your project professionally in VS Code and GitHub, arrange your files according to this layout:

├── data/
│   └── AirPassengers.csv         # Automatically generated local dataset
├── notebooks/
│   └── exploration.ipynb         # Interactive visual sandbox for data discovery
├── src/
│   ├── preprocess.py             # Automated cleaning & lag feature engine
│   └── train.py                  # ML model training, evaluation, and chart generator
├── .gitignore                    # Excludes venv/ and heavy local files from GitHub
├── predictive_trends.png         # Generated model forecast output chart
├── README.md                     # Project documentation and summary (Storefront)
└── requirements.txt              # Project dependency package manifest

---

## 📦 2. Dependencies (requirements.txt)
Create a file named requirements.txt in your project root and add the following dependencies:

pandas
numpy
matplotlib
seaborn
scikit-learn
notebook

To install these packages via your VS Code integrated terminal, run:
pip install -r requirements.txt

---

## 💻 3. Source Code Architecture

### ⚡ Data Preprocessing (src/preprocess.py)
import pandas as pd
import numpy as np

def load_and_clean_data(file_path):
    df = pd.read_csv(file_path)
    df.columns = ['Month', 'Passengers']
    df['Month'] = pd.to_datetime(df['Month'])
    return df

def engineer_features(df):
    df['Timestep'] = np.arange(len(df))
    df['Year'] = df['Month'].dt.year
    df['Month_Num'] = df['Month'].dt.month
    df['Lag_12'] = df['Passengers'].shift(12)
    df = df.dropna().reset_index(drop=True)
    return df

if __name__ == "__main__":
    raw_data = load_and_clean_data('../data/AirPassengers.csv')
    processed_data = engineer_features(raw_data)
    print("✨ Preprocessing Pipeline Complete!")

### 🎯 Model Training & Evaluation (src/train.py)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from preprocess import load_and_clean_data, engineer_features

def train_predictive_model():
    df = load_and_clean_data('../data/AirPassengers.csv')
    df = engineer_features(df)
    
    features = ['Timestep', 'Lag_12']
    X = df[features]   
    y = df['Passengers']   
    
    test_horizon = 24
    X_train, X_test = X[:-test_horizon], X[-test_horizon:]
    y_train, y_test = y[:-test_horizon], y[-test_horizon:]
    
    dates_train = df['Month'][:-test_horizon]
    dates_test = df['Month'][-test_horizon:]

    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print(f"Mean Absolute Error (MAE): {mae:.2f} thousand passengers")
    print(f"R² Score: {r2:.2f}")

    plt.figure(figsize=(12, 6))
    plt.plot(dates_train, y_train, label='Historical Training Data', color='royalblue')
    plt.plot(dates_test, y_test, label='Actual Future Growth', color='darkgreen', marker='o', markersize=4)
    plt.plot(dates_test, predictions, label='Model Trend Forecast', color='crimson', linestyle='--')
    plt.title('Predictive Analytics: Airline Passenger Trend Forecast', fontweight='bold')
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig('../predictive_trends.png', dpi=300)
    plt.show()

if __name__ == "__main__":
    train_predictive_model()

---

## 📝 4. Documentation Overview (README.md)

## 📌 Project Architecture
This repository implements an end-to-end supervised learning solution to perform automated Predictive Trend Forecasting using linear regression frameworks. By analyzing historical sequential milestones (Monthly Airline Passenger Volumes), the algorithm separates long-term baseline growth lines from cyclical, recurring seasonal spikes. This allows businesses to forecast resource allocation budgets, optimize supply chains, and identify future demand horizons.

## 🛠️ Technological Specifications
* Development IDE: VS Code
* Language Core: Python 3.10+
* Data Core Processing: pandas, numpy
* Mathematical Modeling: scikit-learn
* Graphical Visualizations: matplotlib, seaborn

## 📊 Analytical Methodology
1. Isolated Data Ingestion: The pipeline safely parses local records (data/AirPassengers.csv) to feed the processing models cleanly.
2. Dimension Standard Sequence: Distance and trend-based mathematical models require explicit temporal tracking. The pipeline converts datetimes into continuous numerical vectors (Timestep) to map overall directional trajectories across long timelines.
3. Advanced Feature Engineering: A basic regression model natively assumes a straight-line trajectory and cannot interpret cyclical fluctuations. The processing pipeline extracts a Lag_12 feature (data from exactly 12 months prior), forcing the model to recognize and replicate annual surges.
4. Chronological Validation Split: Standard random validation cross-splits introduce data leakage by using future data points to predict past records. To ensure strict real-world validity, this framework locks the final 24 months of the dataset completely away as a testing horizon.

---

## 📈 Strategic Phases & Analytical Insights

The implementation evaluates and maps metrics across distinct phase horizons to maximize business planning:

| Horizon | Analytical Target Variable | Trend Profile | Seasonality Profile | Core Targeted Business Strategy |
| :---: | :--- | :---: | :---: | :--- |
| **Historical Train** | *Baseline Trajectory* | Continuous Growth | Cyclic Surges | Benchmarks long-term infrastructure capacities and long-term scaling thresholds. |
| **Lag_12 Context** | *Seasonal Echo* | Identical Anchor | Twelve-Month Shift | Automates peak seasonal hiring projections, holiday fleet scaling, and marketing shifts. |
| **Model Forecast** | *Predicted Future Growth* | System Traveled | Replicated Wave | Drives data-backed inventory purchasing, proactive supply chain expansion, and budget allocation. |
| **Ground Truth** | *Unseen Testing Target* | True Output | Actual Validation | Used as the terminal evaluation matrix to score margin errors and verify prediction parameters. |

---

## 🚀 Execution Configurations

### 1. Initialize Repository Environments
git clone https://github.com/arshiatasneeem/predictive-analytics-project.git
cd predictive-analytics-project

### 2. Local Environment Setup
Ensure all library requirements are fully fulfilled inside your local environment terminals:
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt

### 3. Executing the Program Pipeline
cd src
python preprocess.py
python train.py

### 🎯 Evaluation Performance Metrics & Visual Output
Upon execution, train.py dynamically scores the model pipeline utilizing Mean Absolute Error (MAE) and the $R^2$ Score (Coefficient of Determination). 

The script automatically exports your final evaluation line plot directly to the project root directory as predictive_trends.png, tracking your model trend forecast line perfectly against true future validation trends:

![Predictive Trend Forecast](./predictive_trends.png)