# -*- coding: utf-8 -*-
"""Flask App Skeleton with Gradient Boosting Eurovision Model Prediction"""
from flask import Flask, request, render_template, url_for
import joblib
import numpy as np

# Initialize the Flask application
app = Flask(__name__)

# --- LOAD YOUR SAVED MODEL ---
model = joblib.load('gradient_boosting_eurovision_model.pkl')

@app.route('/')
def home():
    """Renders the main page."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    Handles the prediction request for the Eurovision points regressor.
    Expects form fields: energy, acousticness, speechiness, tempo, liveness
    """
    try:
        # 1. Extract features from the HTML form (ensure names match your form)
        feature_names = ['energy', 'acousticness', 'speechiness', 'tempo', 'liveness']
        feature_values = [float(request.form.get(name, 0)) for name in feature_names]

        # 2. Prepare features for model prediction
        final_features = np.array(feature_values).reshape(1, -1)

        # 3. Make a prediction using the loaded model
        prediction = model.predict(final_features)[0]
        output = f"Predicted Eurovision Points: {round(prediction, 2)}"
    except Exception as e:
        output = f"An error occurred: {e}"
    return render_template('index.html', prediction_text=output)

# You can add more routes here if needed

if __name__ == "__main__":
    # The debug=True flag is helpful for development
    app.run(debug=True)