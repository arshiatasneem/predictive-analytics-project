import pandas as pd
import numpy as np

def load_and_clean_data(file_path):
    """Loads dataset, fixes column headers, and handles anomalies."""
    df = pd.read_csv(file_path)
    df.columns = ['Month', 'Passengers']
    
    # Ensure date format is standardized
    df['Month'] = pd.to_datetime(df['Month'])
    return df

def engineer_features(df):
    """Generates numerical timesteps and rolling indicators for forecasting."""
    # Continuous time tracking step
    df['Timestep'] = np.arange(len(df))
    
    # Extract Calendar Specific sub-features
    df['Year'] = df['Month'].dt.year
    df['Month_Num'] = df['Month'].dt.month
    
    # Lag Features: Look at passenger counts from 1 month ago and 12 months ago
    df['Lag_1'] = df['Passengers'].shift(1)
    df['Lag_12'] = df['Passengers'].shift(12)
    
    # Because shifting data creates empty rows at the beginning, drop them safely
    df = df.dropna().reset_index(drop=True)
    
    return df

if __name__ == "__main__":
    # Quick execution test to confirm it runs clean
    raw_data = load_and_clean_data('../data/AirPassengers.csv')
    processed_data = engineer_features(raw_data)
    print("✨ Preprocessing Pipeline Complete! Sample output:")
    print(processed_data.head(5))