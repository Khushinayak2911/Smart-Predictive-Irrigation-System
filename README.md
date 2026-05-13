# Sensorless Smart Irrigation Framework using Hybrid LSTM-XGBoost

   **Objective:** Developed a "sensorless" smart irrigation framework that replaces expensive physical IoT soil sensors with a proactive, AI-driven weather analysis system.

   **Technical Implementation:**
   * Engineered a dual-stage Hybrid Deep Learning architecture.
   * Implemented a 72-hour sliding window algorithm on historical climate data to capture atmospheric momentum.
   * Utilized an LSTM neural network purely as a temporal feature extractor to understand weather trends.
   * Fed the extracted deep features into an XGBoost meta-regressor to calculate precise moisture levels.

   **Deployment & Impact:**
   * Serialized the trained models (.keras and .pkl) to decouple training from inference, ensuring instant predictions.
   * Deployed an interactive frontend dashboard using Streamlit.
   * Achieved an R-squared accuracy of 75.60%, enabling proactive water conservation.