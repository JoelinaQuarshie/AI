def load_data(filepath):
    import pandas as pd
    data = pd.read_csv(filepath)
    return data

def preprocess_data(data):
    from sklearn.preprocessing import StandardScaler
    
    # Drop rows with missing values
    data = data.dropna()
    
    # Define features (X) and target (y)
    X = data.drop("Risk", axis=1)
    y = data["Risk"]
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, y, scaler

def train_model(X, y):
    from sklearn.linear_model import LogisticRegression
    
    model = LogisticRegression(max_iter=4000)
    model.fit(X, y)
    
    return model

def predict(model, scaler, input_data):
    input_data_scaled = scaler.transform(input_data)
    prediction = model.predict(input_data_scaled)
    probability = model.predict_proba(input_data_scaled)[:, 1]
    
    return prediction, probability

def save_model(model, scaler, model_filepath, scaler_filepath):
    import joblib
    joblib.dump(model, model_filepath)
    joblib.dump(scaler, scaler_filepath)

def load_model(model_filepath, scaler_filepath):
    import joblib
    model = joblib.load(model_filepath)
    scaler = joblib.load(scaler_filepath)
    return model, scaler