# Customer Churn Prediction

## Overview

This project predicts whether a customer is likely to leave a company (customer churn prediction) using Machine Learning models. The system performs preprocessing, feature engineering, model training, evaluation, and deployment using Streamlit.

---

## Problem Statement

Customer churn directly affects business revenue. The objective of this project is to build a classification model that predicts whether a customer will churn based on customer behavior and service usage patterns.

---

## Dataset

Dataset Used: Telco Customer Churn Dataset

Features include:

* Gender
* Senior Citizen
* Partner
* Dependents
* Tenure
* Contract Type
* Payment Method
* Monthly Charges
* Total Charges
* Internet Services

Target Variable:

* Churn (Yes / No)

---

## Project Structure

customer-churn-prediction/

├── notebooks/
│ └── churn_training.ipynb

├── models/
│ ├── churn_model.pkl
│ ├── scaler.pkl
│ ├── encoders.pkl
│ └── target_encoder.pkl

├── data/
│ └── Telco-Customer-Churn.csv

├── app.py

├── requirements.txt

├── README.md

└── .gitignore

---

## Workflow

1. Data Collection
2. Data Cleaning
3. Feature Encoding
4. Feature Scaling
5. Train-Test Split
6. Model Training
7. Model Evaluation
8. Model Selection
9. Model Saving
10. Streamlit Deployment

---

## Models Used

* Logistic Regression
* Random Forest Classifier
* XGBoost Classifier

Best-performing model is automatically saved.

---

## Installation

Clone Repository:

git clone YOUR_REPOSITORY_LINK

Move into folder:

cd customer-churn-prediction

Install dependencies:

pip install -r requirements.txt

---

## Train Model

Run notebook in Google Colab:

churn_training.ipynb

Download saved files:

* churn_model.pkl
* scaler.pkl
* encoders.pkl
* target_encoder.pkl

Move them into:

models/

---

## Run Streamlit App

streamlit run app.py

---

## Results

* Classification Accuracy: ~80–88% (depends on model and preprocessing)
* Supports real-time predictions
* Provides probability score for churn risk

---

## Future Improvements

* Hyperparameter Tuning
* Explainable AI (SHAP)
* MLflow Tracking
* Docker Deployment
* FastAPI Integration
* CI/CD Pipeline
* Cloud Deployment

---

## Skills Demonstrated

* Machine Learning
* Classification
* Feature Engineering
* Data Preprocessing
* Model Evaluation
* Deployment
* Streamlit
* Model Serialization

---

## Author

Name: Priyal Parmar 

Interested in Applied ML, Deep Learning, and MLOps
