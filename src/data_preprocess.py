import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import joblib

def load_data(path='data/vortex_data_cleaned.csv'):
    df = pd.read_csv(path)
    return df

def preprocess_features(df, label_col='vortex_type'):    # Encode label
    df = df.copy()
    df[label_col] = df[label_col].astype(str)
    X = df.select_dtypes(include=[np.number]).copy()    # Use sklearn LabelEncoder outside if needed
    if label_col in X.columns:
        X = X.drop(columns=[label_col])
        y = df[label_col].values
    return X, y

def fit_scaler(X, path='models/scaler.pkl'):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, path)
    return scaler

def load_scaler(path='models/scaler.pkl'):
    return joblib.load(path)