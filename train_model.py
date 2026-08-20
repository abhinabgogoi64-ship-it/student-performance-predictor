import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib


# Load dataset
df = pd.read_csv("StudentsPerformance.csv")


# Feature engineering
df["Average_score"] = (
    df["math score"] +
    df["reading score"] +
    df["writing score"]
) / 3


# Encode categorical variables
df_encoded = pd.get_dummies(df, drop_first=True)


# Target
y = df_encoded["Average_score"]


# Features
# Remove the three subject scores because they directly create Average_score
X = df_encoded.drop(
    columns=["Average_score", "math score", "reading score", "writing score"]
)


# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# Train Linear Regression
model = LinearRegression()
model.fit(X_train, y_train)


# Evaluate
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("Model trained successfully!")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)


# Save model
joblib.dump(model, "student_model.pkl")

# Save the feature columns
joblib.dump(X.columns.tolist(), "model_columns.pkl")

print("Model saved successfully!")