import pandas as pd
import numpy as np
import plotly.express as px

# Function which returns values for app
def overall_churn_and_tenure(df):
    # Churned data frame 
    churned_df = df[df['Churn'] == 'Yes']
    num_churned = len(churned_df)

    # Tenure breakdown for churned customers
    avgchurnedtenure = round(churned_df['tenure'].mean(), 2)
    medianchurnedtenure = churned_df['tenure'].median()

    # Churn rates 
    overallCR = num_churned / len(df)
    return   num_churned, overallCR, avgchurnedtenure, medianchurnedtenure



def month_and_year_churnrates(df):
    active_df = df[df['Churn'] == 'No']
    churned_df = df[df['Churn'] == 'Yes']

    #  Start date for active customers will be current months minus tenure
    endofcurrentmonth = pd.Timestamp.today().normalize() + pd.offsets.MonthEnd(0)
    active_df['EndDate'] = endofcurrentmonth
    active_df["StartDate"] = active_df["tenure"].apply(
        lambda x: endofcurrentmonth - pd.DateOffset(months=x)
    )

    # Create a row per month from start to current month for active customers
    active_df["Month"] = active_df["StartDate"].apply(
        lambda x: pd.date_range(
            start=x,
            end=endofcurrentmonth,
            freq="ME"      # Month End frequency
        )
    )
    active_df = active_df.explode("Month").reset_index(drop=True)


    # Create StartDate, EndDate and months for churned customers
    churned_df["EndDate"] = pd.to_datetime(
        np.random.choice(
            pd.date_range(endofcurrentmonth - pd.DateOffset(months = 60),
                            endofcurrentmonth,
                            freq="ME"),
            size=len(churned_df)
        )
    )

    churned_df["StartDate"] = churned_df.apply(
        lambda row: row["EndDate"] - pd.DateOffset(months=row["tenure"]),
        axis=1
    )

    churned_df['Month'] = churned_df.apply(
        lambda row: pd.date_range(
            start = row["StartDate"],
            end = row['EndDate'],
            freq= "ME"
        ),
        axis = 1
    )
    churned_df = churned_df.explode('Month').reset_index(drop=True)

    # Update Churn status for each month
    churned_df["Churn"] = np.where(
        churned_df["Month"] == churned_df["EndDate"],
        "Yes",
        "No"
    )

    # Combine both data sets for customer history
    customer_hist = pd.concat([active_df, churned_df], ignore_index = True)

    # Calculate the monthly churn rate data set
    monthly_churn = (
        customer_hist.groupby('Month')
        .agg(
            Customers=('customerID', 'nunique'),
            Churned=('Churn', lambda x: (x == 'Yes').sum())
        )
        .reset_index()
    )

    monthly_churn['Year'] = monthly_churn['Month'].dt.year

    monthly_churn['ChurnRate'] = (
        monthly_churn['Churned'] / monthly_churn['Customers']
    )


    ## Avg Monthly Churn Rate
    avgmonthlycr = monthly_churn['ChurnRate'].where(monthly_churn['Churned'] > 0).mean()


    ## Can calculate the average yearly using the formula Annual Churn = 1 - (1 - m)^12
    avgyearlycr = 1 - (1 - avgmonthlycr) ** 12

    return avgmonthlycr, avgyearlycr, monthly_churn



## Function to return visuals to app
def visuals(df, monthly_churn):
    x = df[df['Churn'] == 'Yes']
    fig = px.histogram(x, x = 'tenure', nbins = 12, title = 'Tenure (Months) Distribution')


    fig2 = px.line(
        monthly_churn[monthly_churn['Churned'] > 0],
        x='Month',
        y='ChurnRate',
        title='Monthly Churn Rate Over Time',
        markers=True
    )
    fig2.update_layout(
        xaxis_title='Month',
        yaxis_title='Churn Rate',
        yaxis_tickformat='.1%'
    )
    return fig, fig2