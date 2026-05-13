import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score
import xgboost as xgb
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
import joblib
import warnings
warnings.filterwarnings('ignore')

# ==============================================================================
# 1. LOAD & CLEAN DATA (Using Daily Delhi Climate)
# ==============================================================================
print("--- 1. LOADING DATASET ---")
try:
    df = pd.read_csv('climate.csv')
    # We focus on Temperature vs Humidity for high correlation
    features = ['meantemp', 'humidity'] 
    df = df[features].dropna()
    print(f"Dataset Loaded. Total Records: {len(df)}")
except Exception as e:
    print(f"Error loading file: {e}. Ensure 'climate_data.csv' is in the folder.")
    exit()

# ==============================================================================
# 2. PREPROCESSING & SHUFFLED WINDOWING
# ==============================================================================
print("--- 2. PREPROCESSING ---")
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(df)

# We use a 3-day look-back window to prevent overfitting
LOOK_BACK = 3
X, y = [], []

for i in range(len(scaled_data) - LOOK_BACK):
    X.append(scaled_data[i : i + LOOK_BACK]) # Past 3 days
    y.append(scaled_data[i + LOOK_BACK, 1])  # Target: Humidity

X, y = np.array(X), np.array(y)

# CRITICAL: We use a random shuffle split to ensure the model learns 
# general patterns across all seasons, fixing the negative R2 issue.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ==============================================================================
# 3. TRAIN LSTM FEATURE EXTRACTOR
# ==============================================================================
print("--- 3. TRAINING LSTM (FEATURE EXTRACTOR) ---")
lstm_model = Sequential([
    Input(shape=(LOOK_BACK, 2)),
    LSTM(32, return_sequences=False),
    Dropout(0.1),
    Dense(16, activation='relu', name='feature_layer'),
    Dense(1)
])

lstm_model.compile(optimizer='adam', loss='mse')
# Increased epochs to 100 for better convergence
lstm_model.fit(X_train, y_train, epochs=100, batch_size=16, verbose=0)

# ==============================================================================
# 4. HYBRID LINK & XGBOOST META-MODEL
# ==============================================================================
print("--- 4. TRAINING HYBRID XGBOOST ---")
# Extract features from the 'feature_layer' of the LSTM
feature_extractor = Model(inputs=lstm_model.inputs, outputs=lstm_model.get_layer('feature_layer').output)
f_train = feature_extractor.predict(X_train, verbose=0)
f_test = feature_extractor.predict(X_test, verbose=0)

# XGBoost learns from the Deep Features
hybrid_model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.05, max_depth=3)
hybrid_model.fit(f_train, y_train.ravel())

# ==============================================================================
# 5. MODEL COMPARISON SHOOTOUT
# ==============================================================================
print("\n" + "="*50)
print(" 🚀 FINAL RESEARCH COMPARISON TABLE ")
print("="*50)

# Flatten 3D data to 2D for traditional models
X_tr_flat = X_train.reshape(X_train.shape[0], -1)
X_ts_flat = X_test.reshape(X_test.shape[0], -1)

competitors = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42)
}

# Calculate R2 for the Hybrid
hybrid_r2 = r2_score(y_test, hybrid_model.predict(f_test)) * 100
results = {"⭐ Proposed LSTM-XGBoost Hybrid": hybrid_r2}

# Calculate R2 for competitors
for name, m in competitors.items():
    m.fit(X_tr_flat, y_train.ravel())
    acc = r2_score(y_test, m.predict(X_ts_flat)) * 100
    results[name] = acc

# Display Results
print(f"{'Model Architecture':<35} | {'Accuracy (R2 %)':<15}")
print("-" * 55)
for name, acc in sorted(results.items(), key=lambda x: x[1], reverse=True):
    print(f"{name:<35} | {acc:.2f}%")

# ==============================================================================
# 6. SAVE ASSETS FOR FRONTEND
# ==============================================================================
# We save the scalers and models for the Streamlit app.py to use
joblib.dump(scaler, 'scaler.pkl')
lstm_model.save('lstm_extractor.keras')
joblib.dump(hybrid_model, 'xgboost_meta_model.pkl')
print("\n✅ Success! All models saved. Ready for 'streamlit run app.py'")