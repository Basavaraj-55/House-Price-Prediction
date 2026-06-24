# Import Required Libraries

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

# ------------------------------------
# Load Dataset
# ------------------------------------

df = pd.read_csv(
    "house_price_regression_dataset.csv"
)

# ------------------------------------
# Separate Features and Target
# ------------------------------------

X = df.drop(
    "House_Price",
    axis=1
)

y = df["House_Price"]

# ------------------------------------
# Train Test Split
# ------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ------------------------------------
# Feature Scaling
# ------------------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(
    X_train
)

X_test = scaler.transform(
    X_test
)

# ------------------------------------
# Train Linear Regression Model
# ------------------------------------

model = LinearRegression()

model.fit(
    X_train,
    y_train
)

# ------------------------------------
# Save Model
# ------------------------------------

joblib.dump(
    model,
    "house_price_model.pkl"
)

# ------------------------------------
# Save Scaler
# ------------------------------------

joblib.dump(
    scaler,
    "scaler.pkl"
)

# ------------------------------------
# Success Message
# ------------------------------------

print("Model Saved Successfully")

print("house_price_model.pkl created")

print("scaler.pkl created")