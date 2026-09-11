# 📊 Customer Churn Prediction

A Machine Learning project that predicts whether a telecom customer is likely to **Churn** or **Stay** based on customer usage and billing information.

## 📌 Project Overview

Customer churn is an important problem for telecom companies because losing customers can directly affect business revenue.

This project uses Machine Learning to identify customers who are likely to leave the service.

The trained Random Forest model takes customer information such as:

- Tenure
- Monthly Charges
- Total Charges

and predicts whether the customer is likely to **Churn** or **Stay**.

## 🎯 Objectives

- Predict customer churn using Machine Learning.
- Analyze telecom customer data.
- Preprocess and clean the dataset.
- Convert categorical values into numerical values.
- Scale numerical features using StandardScaler.
- Train a Random Forest Classification model.
- Evaluate model performance.
- Save the trained model for future predictions.
- Build an interactive Streamlit application.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Imbalanced-learn (SMOTE)
- Joblib
- Streamlit
- Jupyter Notebook

## 🤖 Machine Learning Model

### Random Forest Classifier

The main prediction model used in the application is **Random Forest Classifier**.

Random Forest is a supervised Machine Learning classification algorithm that combines multiple decision trees to make predictions.

The model predicts two possible outcomes:

```text
0 → Customer is likely to Stay
1 → Customer is likely to Churn