import pandas as pd
import numpy as np
import random
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

# --- 1. GENERATE DATA (Simulating 1 Year of Sensors) ---
print("1. Generating Synthetic Data...")
days = pd.date_range(start='2025-01-01', end='2026-02-02', freq='D')
n = len(days)

# Create patterns: Temp up/down, Rain random
data = {
    'Date': days,
    'Temperature': [25 + 10 * np.sin(i/30) + np.random.normal(0, 2) for i in range(n)],
    'Humidity': [60 - 15 * np.sin(i/30) + np.random.normal(0, 5) for i in range(n)],
    'Rainfall': [max(0, np.random.normal(5, 10)) if random.random() < 0.2 else 0 for _ in range(n)]
}

# Calculate Moisture Logic
moisture = []
current_m = 50
for i in range(n):
    drying = (data['Temperature'][i] * 0.5) 
    wetting = data['Rainfall'][i] * 2
    current_m = current_m - drying + wetting
    current_m = max(10, min(90, current_m))
    moisture.append(current_m)

df = pd.DataFrame(data)
df['Soil_Moisture'] = moisture

# --- 2. PREPARE FOR AI (Create "Next Day" Target) ---
# We teach the AI to look at "Today" and predict "Tomorrow"
df['Target_Next_Day'] = df['Soil_Moisture'].shift(-1)
df = df.dropna()

X = df[['Temperature', 'Humidity', 'Rainfall', 'Soil_Moisture']]
y = df['Target_Next_Day']

# Split data: 80% for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 3. TRAIN MODEL ---
print("2. Training Random Forest Model...")
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# --- 4. TEST ACCURACY ---
predictions = model.predict(X_test)
accuracy = r2_score(y_test, predictions) * 100
print(f"   Model Accuracy: {accuracy:.2f}%")

# --- 5. SAVE THE BRAIN ---
joblib.dump(model, 'irrigation_model.pkl')
print("3. Success! Model saved as 'irrigation_model.pkl'")

# --- 6. DEMO PREDICTION ---
print("\n--- TEST: Simulating Tomorrow's Prediction ---")
# Input: Temp=32, Humidity=35, Rain=0, Current Moisture=40
test_input = [[ 15,12,9,12]] 
predicted_val = model.predict(test_input)[0]

print(f"If today is Hot (32°C) and Dry (40% moisture)...")
print(f"The AI predicts tomorrow's moisture will be: {predicted_val:.2f}%")

if predicted_val < 30:
    print("DECISION: TURN PUMP ON")
else:
    print("DECISION: DO NOT WATER ")

def generate_schedule(predicted_moisture, rainfall_forecast):
    # --- 1. SET THRESHOLDS ---
    CRITICAL_LEVEL = 30.0  # Soil shouldn't drop below 30%
    
    print(f"\n--- SCHEDULING DECISION ---")
    print(f"Predicted Moisture for Tomorrow: {predicted_moisture:.2f}%")
    
    # --- 2. CHECK RAIN (Don't water if it's going to rain) ---
    if rainfall_forecast > 5.0:
        return "STATUS: Rain forecasted. NO IRRIGATION needed."

    # --- 3. COMPARE WITH THRESHOLD ---
    if predicted_moisture < CRITICAL_LEVEL:
        # Calculate how much water is missing
        deficit = CRITICAL_LEVEL - predicted_moisture
        return f"STATUS: SCHEDULED. Turn on pump for {int(deficit * 2)} minutes to restore moisture."
    
    else:
        return "STATUS: HEALTHY. Soil moisture is sufficient. No action."

# --- TEST THE SCHEDULER ---
# Imagine your ML model predicted 25% moisture for tomorrow
# And the weather forecast says 0mm rain
print(generate_schedule(predicted_moisture=25.0, rainfall_forecast=0.0))