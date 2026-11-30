
import streamlit as st
import pandas as pd
import joblib
import json
from data import overall_churn_and_tenure
from data import month_and_year_churnrates
from data import visuals
from model import train_and_save
from model import predict


# Read in data set
df = pd.read_csv('Telco-Customer-Churn.csv')

# Call functions
num_churned, overallCR, avgchurnedtenure, medianchurnedtenure = overall_churn_and_tenure(df)
avgmonthlycr, avgyearlycr, monthly_churn = month_and_year_churnrates(df)
fig, fig2 = visuals(df, monthly_churn)
accuracy = train_and_save(df)

# Load saved objects
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")
coeffs = pd.read_csv("coefficients.csv")



############   App Layout ##########################

# Hide Streamlit interface elements
st.markdown("""
    <style>
        /* Hide main menu */
        #MainMenu {
            visibility: hidden;
        }

        /* Hide header */
        header {
            visibility: hidden;
        }

        /* Hide toolbar */
        [data-testid="stToolbar"] {
            display: none !important;
        }

        /* Hide deploy button */
        [data-testid="stDeployButton"] {
            display: none !important;
        }

        /* Hide status widget */
        [data-testid="stStatusWidget"] {
            display: none !important;
        }

        /* Hide footer */
        footer {
            visibility: hidden;
        }
    </style>
""", unsafe_allow_html=True)


# Heading
st.title('Customer Churn Example')
st.write("This example uses the public Telco Customer Churn sample data set which contains data on ", len(df), "customers.")
st.write("The aim of this is to investigate overall churn rates, churn rates broken down by certain customer categories and develop a model which could predict whether a customer will chrun.")

# Initial Data Set displau
st.subheader("Data Set")
st.dataframe(df.head(100))

## Churned Customer Tenure
st.header("Churned Customers Tenure")
col1, col2, col3 = st.columns(3)
col1.metric("Churned Customers", num_churned)
col2.metric("Avg Churned Tenure", avgchurnedtenure)
col3.metric("Median Churned Tenure", medianchurnedtenure)

st.plotly_chart(fig, width="stretch")

## Churn Rates
st.header("Churn Rates")
st.write("The standard formula for churn rate is: CR = Customers Lost During Period / Customers At Start of Period * 100%")
st.write("This can easily be applied to the monthly churn rate as it requires the number of customers at the start of the month divided by the number of churned at the end.")
st.write("The average monthly churn rate can then be calculated but a different approach is required for average yearly churn rate.")
st.write("Once the average monthly churn (M) is calculated, the following formula can be used for the annual churn rate: Annual Churn = 1 - (1-M)^12")
col1, col2, col3 = st.columns(3)
col1.metric("Overall Churn Rate", f"{overallCR:.1%}")
col2.metric("Avg Monthly Churn Rate", f"{avgmonthlycr:.1%}")
col3.metric("Avg Yearly Churn Rate", f"{avgyearlycr:.1%}")

st.plotly_chart(fig2, width="stretch")


## Customer Churn Prediction
st.header("Customer Churn Prediction")
st.write("A very common use case with a data set like this is to create a model which predicts the likelihood a customer will churn based on their parameters.")
st.write("These types of models can then be used to identify customers who are likely to churn and allow the business the opportunity to retain them.")
st.write("For this case, a simple logistic regression model will be used as it is easy to set up, can be easily interpreted and it shows which are the main drivers of churn. There are much more complex models which may produce greater accuracy but this will suffice for this scenario.")

## Logistic Model Accuracy and Coefficients
st.subheader("Logistic Regression Model")
st.write("The accuracy of the model and the coefficient values of the parameters can be seen below.")
st.write("The coefficient value of the paramater value shows the impact it has on increasing or decreasing the likelihood of churn.")
st.write("Positive values increase likelihood and negative decrease and the magnitude of the value is the impact it has.")
st.write("Businesses could then use these values to identify influential parameters that increase the likelihood of churn and address them.")
st.write("Prediction Accuracy: ", f"{accuracy:.1%}")
st.write(coeffs)

## Probability Churn Predictor
st.subheader("Churn Probability Calculator")
st.write("Now that the model has been built, a simple calculator like the one below can take the inputs of a single client and return the likelihood that customer will churn.")

gender_col, senior_col, partner_col = st.columns(3)
gender = gender_col.selectbox("Gender", ["Male", "Female"])
senior = senior_col.selectbox("Senior Citizen", [0, 1])
partner = partner_col.selectbox("Partner", ["Yes", "No"])

dependents_col, tenure_col, phone_col = st.columns(3)
dependents = dependents_col.selectbox("Dependents", ["Yes", "No"])
tenure = tenure_col.slider("Tenure (months)", 0, 72)
phone = phone_col.selectbox("Phone Service", ["Yes", "No"])

multiplelines_col, internet_col, security_col = st.columns(3)
multiplelines = multiplelines_col.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
internet = internet_col.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
security = security_col.selectbox("Online Security", ["Yes", "No", "No internet service"])

backup_col, protection_col, techsupport_col = st.columns(3)
backup = backup_col.selectbox("Online Backup", ["Yes", "No", "No internet service"])
protection = protection_col.selectbox("Device Protection", ["Yes", "No", "No internet service"])
techsupport = techsupport_col.selectbox("Tech Support", ["Yes", "No", "No internet service"])

streamingtv_col, streamingmovies_col, contract_col = st.columns(3)
streamingtv = streamingtv_col.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
streamingmovies = streamingmovies_col.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
contract = contract_col.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

paperless_col, payment_col = st.columns(2)
paperless = paperless_col.selectbox("Paperless Billing", ["Yes", "No"])
payment = payment_col.selectbox("Payment Method", [
    "Electronic check", "Mailed check",
    "Bank transfer (automatic)", "Credit card (automatic)"
])

monthlycharges_col, totalcharges_col = st.columns(2)
monthlycharges = monthlycharges_col.number_input("Monthly Charges", min_value=0.0)
totalcharges = totalcharges_col.number_input("Total Charges", min_value=0.0)


if st.button("Predict Churn Probability"):
    input_data = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiplelines,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "Protection": protection,
        "TechSupport": techsupport,
        "StreamingTV": streamingtv,
        "StreamingMovies": streamingmovies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthlycharges,
        "TotalCharges": totalcharges
    }

    proba = predict(input_data)
    st.write(f"Churn Probability: **{proba:.2f}**")