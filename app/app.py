from flask import Flask
from flask import render_template
from flask import request

import numpy as np
import pandas as pd
import joblib
import os


# ====================================
# Flask App Initialization
# ====================================

app = Flask(__name__)


# ====================================
# Absolute Paths
# ====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "..",
    "models",
    "logistic_regression_weights.npy"
)

SCALER_PATH = os.path.join(
    BASE_DIR,
    "..",
    "models",
    "scaler.pkl"
)

ENCODER_PATH = os.path.join(
    BASE_DIR,
    "..",
    "models",
    "label_encoders.pkl"
)


# ====================================
# Load Scaler
# ====================================

scaler = joblib.load(SCALER_PATH)

print("Scaler Loaded Successfully!")


# ====================================
# Load Label Encoders
# ====================================

label_encoders = joblib.load(
    ENCODER_PATH
)

print("Label Encoders Loaded Successfully!")


# ====================================
# Load Model Parameters
# ====================================

model_parameters = np.load(
    MODEL_PATH,
    allow_pickle=True
).item()

weights = model_parameters["weights"]

bias = model_parameters["bias"]

feature_order = model_parameters["feature_names"]

print("Model Loaded Successfully!")


# ====================================
# Dynamic Dropdown Values
# ====================================

gender_options = list(
    label_encoders["Gender"].classes_
)

department_options = list(
    label_encoders["Department"].classes_
)

education_options = list(
    label_encoders["Education_Level"].classes_
)


# ====================================
# Sigmoid Function
# ====================================

def sigmoid(z):

    return 1 / (1 + np.exp(-z))


# ====================================
# Prediction Function
# ====================================

def predict(X):

    linear_model = np.dot(X, weights) + bias

    probabilities = sigmoid(linear_model)

    predictions = [
        1 if prob >= 0.5 else 0
        for prob in probabilities
    ]

    return np.array(predictions), probabilities


# ====================================
# Home Route
# ====================================

@app.route('/')
def home():

    return render_template(
        'index.html',
        gender_options=gender_options,
        department_options=department_options,
        education_options=education_options
    )


# ====================================
# Prediction Route
# ====================================

@app.route('/predict', methods=['POST'])
def prediction():

    try:

        # ====================================
        # Get Form Data
        # ====================================

        age = float(request.form['age'])

        gender = request.form['gender']

        department = request.form['department']

        experience = float(request.form['experience'])

        salary = float(request.form['salary'])

        work_hours = float(request.form['work_hours'])

        satisfaction = float(request.form['satisfaction'])

        education = request.form['education']


        # ====================================
        # Dynamic Encoding
        # ====================================

        gender_encoded = label_encoders[
            "Gender"
        ].transform([gender])[0]

        department_encoded = label_encoders[
            "Department"
        ].transform([department])[0]

        education_encoded = label_encoders[
            "Education_Level"
        ].transform([education])[0]


        # ====================================
        # Create DataFrame
        # ====================================

        data = pd.DataFrame([{
            'Age': age,
            'Gender': gender_encoded,
            'Department': department_encoded,
            'Years_of_Experience': experience,
            'Monthly_Salary': salary,
            'Work_Hours_Per_Week': work_hours,
            'Job_Satisfaction_Score': satisfaction,
            'Education_Level': education_encoded
        }])


        # ====================================
        # Correct Feature Order
        # ====================================

        data = data[feature_order]


        # ====================================
        # Scale Data
        # ====================================

        scaled_data = scaler.transform(data)


        # ====================================
        # Predict
        # ====================================

        prediction, probability = predict(
            scaled_data
        )

        probability = probability[0]


        # ====================================
        # Prediction Result
        # ====================================

        if prediction[0] == 1:

            result = "⚠️ Employee Likely To Leave"

        else:

            result = "✅ Employee Likely To Stay"


        # ====================================
        # Risk Level
        # ====================================

        if probability >= 0.75:

            risk = "High Risk"

        elif probability >= 0.50:

            risk = "Moderate Risk"

        else:

            risk = "Low Risk"


        # ====================================
        # Return Result
        # ====================================

        return render_template(
            'index.html',
            prediction_text=result,
            probability=round(probability * 100, 2),
            risk_level=risk,
            gender_options=gender_options,
            department_options=department_options,
            education_options=education_options
        )

    except Exception as e:

        return render_template(
            'index.html',
            prediction_text=f"Error : {str(e)}",
            gender_options=gender_options,
            department_options=department_options,
            education_options=education_options
        )


# ====================================
# Run Flask App
# ====================================

if __name__ == "__main__":

    app.run(
        debug=False,
        host='127.0.0.1',
        port=5000
    )