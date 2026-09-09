import pandas as pd
import joblib
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


def train_and_save(df):
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(df['MonthlyCharges'] * df['tenure'])

    X = pd.get_dummies(df.drop(columns=['Churn', 'customerID']), drop_first=True)
    y = df['Churn']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_scaled, y_train)

    # Save model objects
    joblib.dump(model, "model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    joblib.dump(X.columns, "columns.pkl")

    # Save accuracy
    accuracy = accuracy_score(y_test, model.predict(X_test_scaled))

    # Save coefficients
    coeffs = pd.DataFrame({
        "feature": X.columns,
        "coefficient": model.coef_[0]
    })
    coeffs.to_csv("coefficients.csv", index=False)
    return accuracy

def predict(input_dict):
    # Load saved objects
    model = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")
    columns = joblib.load("columns.pkl")

    # Convert input to dataframe
    X = pd.DataFrame([input_dict])

    # One-hot encode using same columns
    X = pd.get_dummies(X)
    X = X.reindex(columns=columns, fill_value=0)

    X_scaled = scaler.transform(X)

    proba = model.predict_proba(X_scaled)[0, 1]
    return proba

