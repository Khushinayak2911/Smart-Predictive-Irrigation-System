import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
import joblib
import warnings
warnings.filterwarnings('ignore')

# ==============================================================================
# 1. LOAD AND MAP KAGGLE DATASET
# ==============================================================================
print("1. Loading Real Kaggle IoT Data...")

# CHANGE THIS if you didn't rename your downloaded file to 'iot_data.csv'
df = pd.read_csv('Agriculture_dataset_with_metadata.csv')

# Rename their 'Moisture' column to match what our pipeline expects
df = df.rename(columns={'Moisture': 'Soil_Moisture'})

# Sort by timestamp to ensure our LSTM reads the data in chronological order
if 'UAV_Timestamp' in df.columns:
    df = df.sort_values(by='UAV_Timestamp').reset_index(drop=True)

# ==============================================================================
# 2. DATA PREPARATION FOR DEEP LEARNING
# ==============================================================================
print("2. Preparing Time-Series Windows...")

scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

# Using only the 3 features available in this dataset
features = ['Temperature', 'Humidity', 'Soil_Moisture']
df_scaled = pd.DataFrame(scaler_X.fit_transform(df[features]), columns=features)
y_scaled = scaler_y.fit_transform(df[['Soil_Moisture']])

LOOK_BACK = 7

def create_sequences(X, y, time_steps):
    Xs, ys = [], []
    for i in range(len(X) - time_steps):
        Xs.append(X.iloc[i:(i + time_steps)].values)
        ys.append(y[i + time_steps])
    return np.array(Xs), np.array(ys)

X_seq, y_seq = create_sequences(df_scaled, y_scaled, LOOK_BACK)

split_idx = int(len(X_seq) * 0.8)
X_train, X_test = X_seq[:split_idx], X_seq[split_idx:]
y_train, y_test = y_seq[:split_idx], y_seq[split_idx:]

# ==============================================================================
# 3. BUILD AND TRAIN THE LSTM
# ==============================================================================
print("3. Building and Training LSTM Model...")

lstm_model = Sequential()
lstm_model.add(Input(shape=(X_train.shape[1], X_train.shape[2])))
lstm_model.add(LSTM(64, return_sequences=False))
lstm_model.add(Dropout(0.2))
lstm_model.add(Dense(32, activation='relu', name='feature_extraction_layer'))
lstm_model.add(Dense(1, activation='linear'))

lstm_model.compile(optimizer='adam', loss='mse')
lstm_model.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.1, verbose=0)

# ==============================================================================
# 4. HYBRID LINK & XGBOOST
# ==============================================================================
print("4. Training XGBoost on Deep Features...")

feature_extractor = Model(inputs=lstm_model.inputs, outputs=lstm_model.get_layer('feature_extraction_layer').output)
lstm_features_train = feature_extractor.predict(X_train, verbose=0)
lstm_features_test = feature_extractor.predict(X_test, verbose=0)

xgb_model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.05, max_depth=4, random_state=42)
xgb_model.fit(lstm_features_train, y_train.ravel())

hybrid_predictions_scaled = xgb_model.predict(lstm_features_test)
r2_hybrid = r2_score(y_test, hybrid_predictions_scaled)

# ==============================================================================
# 5. KAGGLE-STYLE MODEL SHOOTOUT (For Research Paper)
# ==============================================================================
print("\n==================================================")
print(" 🚀 REAL-WORLD IoT DATA: MODEL COMPARISON SHOOTOUT ")
print("==================================================\n")

competitor_models = {
    "Linear Regression": LinearRegression(),
    "K-Nearest Neighbors (KNN)": KNeighborsRegressor(n_neighbors=5),
    "Support Vector Machine (SVR)": SVR(kernel='rbf'),
    "Random Forest (Baseline)": RandomForestRegressor(n_estimators=100, random_state=42)
}

results = {}

# Flatten the 3D LSTM data back to 2D for traditional models
X_train_flat = X_train.reshape(X_train.shape[0], -1)
X_test_flat = X_test.reshape(X_test.shape[0], -1)

print("Training baseline competitor models (this may take a minute)...")
for name, model in competitor_models.items():
    model.fit(X_train_flat, y_train.ravel())
    preds_scaled = model.predict(X_test_flat)
    results[name] = r2_score(y_test, preds_scaled) * 100

# Add your Hybrid Model
results["⭐ Proposed LSTM-XGBoost Hybrid"] = r2_hybrid * 100

# Print the final table
print("\n--- FINAL R-SQUARED ACCURACY ---")
print(f"{'Model Architecture':<35} | {'Accuracy (%)':<10}")
print("-" * 50)
for name, accuracy in sorted(results.items(), key=lambda item: item[1], reverse=True):
    print(f"{name:<35} | {accuracy:.2f}%")

joblib.dump(scaler_X, 'scaler_X.pkl')
joblib.dump(scaler_y, 'scaler_y.pkl')
lstm_model.save('lstm_extractor.keras')
joblib.dump(xgb_model, 'xgboost_meta_model.pkl')