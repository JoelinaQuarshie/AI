import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_data(filepath):
    data = pd.read_csv(filepath)
    return data

def preprocess_data(data):
    # Drop rows with missing values
    data = data.dropna()
    
    # Separate features and target
    X = data.drop("Risk", axis=1)
    y = data["Risk"]
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, y, scaler