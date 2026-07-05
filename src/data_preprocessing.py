import pandas as pd
import os
from sklearn.preprocessing import StandardScaler

def load_and_clean_data(filepath):
    """Data load karta hai aur preprocessing handle karta hai."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset nahi mila: {filepath}")
        
    df = pd.read_csv(filepath)
    print("✅ Data Successfully Load Ho Gaya!")
    
    # Cleaning
    df = df.drop_duplicates()
    
    # Feature Selection (Notebook ke mutabik)
    X = df[['Annual Income (k$)', 'Spending Score (1-100)']]
    
    # Feature Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print("✅ Feature Scaling Completed (Shape: X_scaled.shape)!")
    
    # Save processed data for record
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/processed_data.csv', index=False)
    
    return df, X_scaled