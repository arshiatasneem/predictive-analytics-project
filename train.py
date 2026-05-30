import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Import the automated pipeline functions directly from your preprocess.py file
from preprocess import load_and_clean_data, engineer_features

def train_predictive_model():
    print("🚀 Initializing Predictive Analytics Pipeline...")
    
    # 1. Pipeline Execution: Load, Clean, and Engineer Features
    # Loads AirPassengers.csv and generates Timestep, Year, Month_Num, Lag_1, and Lag_12 features
    raw_df = load_and_clean_data('../data/AirPassengers.csv')
    df = engineer_features(raw_df)
    
    # 2. Select Features and Target Variable
    # Using 'Timestep' tracks the overall upward line direction. 
    # Using 'Lag_12' allows the regression model to recognize the recurring annual seasonality waves.
    features = ['Timestep', 'Lag_12']
    X = df[features]   
    y = df['Passengers']   
    
    # 3. Chronological Train-Test Split (For Time-Series Forecasting)
    # We hold out the last 24 months of historical records to see how accurately our model forecasts the future.
    test_horizon = 24
    X_train, X_test = X[:-test_horizon], X[-test_horizon:]
    y_train, y_test = y[:-test_horizon], y[-test_horizon:]
    
    # Keep track of timestamps for the plotting stage
    dates_train = df['Month'][:-test_horizon]
    dates_test = df['Month'][-test_horizon:]

    # 4. Initialize and Train the Model
    model = LinearRegression()
    model.fit(X_train, y_train)
    print("🎯 Model training completed successfully.")

    # 5. Generate Forecast & Run Evaluation Metrics
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print("\n" + "="*30)
    print("📈 FINAL MODEL EVALUATION METRICS")
    print("="*30)
    print(f"Mean Absolute Error (MAE): {mae:.2f} thousand passengers")
    print(f"R² Score (Variance Explained): {r2:.2f}")
    print("="*30 + "\n")

    # 6. Generate and Format Evaluation Chart
    plt.figure(figsize=(12, 6))
    
    # Plot real training data and actual validation points
    plt.plot(dates_train, y_train, label='Historical Training Data', color='royalblue', linewidth=2)
    plt.plot(dates_test, y_test, label='Actual Future Growth (Ground Truth)', color='darkgreen', marker='o', markersize=4)
    
    # Overlay our predictive model forecast trendline
    plt.plot(dates_test, predictions, label='Model Trend Forecast', color='crimson', linestyle='--', linewidth=2.5)

    # Clean up visual styling to make it portfolio-ready
    plt.title('Predictive Analytics: Advanced Airline Passenger Trend Forecast', fontsize=14, fontweight='bold')
    plt.xlabel('Timeline (Monthly)', fontsize=11)
    plt.ylabel('Passengers (in thousands)', fontsize=11)
    plt.xticks(rotation=45)
    
    # Forces clear readability of dates on the horizontal axis
    plt.gca().xaxis.set_major_locator(plt.MaxNLocator(15)) 
    plt.legend(loc='upper left')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()

    # Save visual plot back to the main project folder root for GitHub README exposure
    plt.savefig('../predictive_trends.png', dpi=300)
    print("📊 Evaluation chart generated and saved to your project root as 'predictive_trends.png'!")
    plt.show()

if __name__ == "__main__":
    train_predictive_model()