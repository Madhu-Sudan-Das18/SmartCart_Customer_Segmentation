# 🛒 SmartCart --- Customer Segmentation & Marketing Strategy Dashboard

SmartCart is a Streamlit dashboard that uses **unsupervised learning to
group e-commerce customers into segments** and provides marketing
playbooks for each segment. It also lets a user enter a new customer's
details, predict the customer's segment, and compare that customer with
the segment average.

The project combines data preprocessing, feature engineering, K-Means
clustering, PCA visualisation, cluster evaluation, and rule-based
marketing recommendations.

## Problem Statement

Generic marketing campaigns can waste marketing budgets, miss
opportunities to retain valuable customers, and fail to identify
customers who may become inactive.

SmartCart addresses this problem by grouping customers according to
their demographic and purchasing behaviour, then associating each group
with a targeted marketing objective, campaigns, channels, offers, and
KPIs.

## Key Features

- **CSV data input:** Automatically loads `smartcart_customers.csv`
  from the application directory when available, or accepts a CSV
  upload through the sidebar.
- **Data preprocessing:** Fills missing `Income` values with the
  median.
- **Feature engineering:** Creates customer age, customer tenure,
  total spending, total number of children, and simplified education
  and living-status categories.
- **Interactive K-Means clustering:** Choose the number of clusters
  (`K`) using a slider from 2 to 10.
- **Cluster evaluation:** Displays Elbow (inertia) and Silhouette
  Score curves to help assess different values of `K`.
- **PCA visualisation:** Displays a two-dimensional view of the
  clusters.
- **New customer prediction:** Enter customer details and assign the
  customer to one of the fitted clusters.
- **Marketing playbooks:** Displays segment-specific objectives,
  campaign ideas, channels, offers, KPIs, and behaviour-based tips.
- **Segment analysis:** Compare cluster profiles with a radar chart
  and summary table.
- **Customer comparison:** Compare the entered customer's numeric
  features with the predicted segment averages.
- **CSV export:** Download the processed customer features with their
  cluster IDs and generated cluster names.
- **Data pipeline inspection:** Review raw data, missing-value
  information, engineered features, distributions, and feature
  correlations.

## How It Works

### 1. Data loading and preprocessing

The application reads customer data from `smartcart_customers.csv` or
from a CSV uploaded in the sidebar.

The backend: - Copies the input DataFrame before processing. - Replaces
missing values in `Income` with the median income. - Converts
`Dt_Customer` to a date. - Maps education categories into
`Undergraduate`, `Graduate`, and `Postgraduate`. - Maps marital-status
categories into `Partner` or `Alone`.

### 2. Feature engineering

The backend creates the following features:

---

  Feature                             How it is calculated

---

  `Age`                               `2026 - Year_Birth`

  `Customer_Tenure_days`              Difference in days between the
                                      latest customer date in the dataset
                                      and each customer's `Dt_Customer`

  `Total_Spending`                    Sum of fruit, fish, gold, meat, and
                                      sweet product spending columns

  `Total_Children`                    `Kidhome + Teenhome`

  `Education`                         Compressed education category

`Living_with`                       Simplified living-status category
--------------------------------------------------------

The backend uses these numeric features for clustering:

`Income`, `Recency`, `NumDealsPurchases`, `NumWebPurchases`,
`NumCatalogPurchases`, `NumStorePurchases`, `NumWebVisitsMonth`,
`Complain`, `Response`, `Age`, `Customer_Tenure_days`, `Total_Spending`,
and `Total_Children`.

The categorical features `Education` and `Living_with` are converted
into dummy/one-hot columns using pandas `get_dummies()`.

### 3. Clustering and visualisation

1. The encoded features are standardised with `StandardScaler`.
2. K-Means is fitted using the selected number of clusters. The
   implementation uses `random_state=42` and `n_init=10`.
3. PCA reduces the scaled feature data to two components for the
   dashboard's cluster scatter plot.
4. Elbow inertia and Silhouette Score are calculated for cluster counts
   from 2 through 10.

The selected `K` is configurable in the dashboard. The application does
not hard-code one universally optimal cluster count; the user can
inspect the evaluation curves and choose a value.

### 4. New customer prediction

The user enters a customer's demographic and purchasing details in Step
2. SmartCart: - Encodes the categorical values. - Aligns the new
customer's columns with the feature columns used when fitting the
current model. - Applies the fitted scaler. - Uses the fitted K-Means
model to predict a cluster.

The dashboard then compares the entered customer's numeric values with
the average values of the assigned cluster.

### 5. Marketing recommendations

The backend assigns a descriptive segment name using cluster averages
relative to overall averages. It then selects a corresponding marketing
playbook.

The implemented segment labels are:

- 👑 High-Value Champions
- 💎 Loyal Spenders
- 🚀 Young Professionals
- 👨‍👩‍👧 Family Budgeters
- 💰 Budget Conscious
- 🛒 Occasional Shoppers
- 📊 Regular Customers

Each playbook can include a marketing objective, recommended campaigns,
channels, offer ideas, and KPIs. Additional behavioural tips are
generated from comparisons involving recency, deal purchases, web
visits, store purchases, catalog purchases, and household children.

These are **rule-based recommendations**, not predictions from a
separately trained marketing model.

## Technology Stack

  Area                       Tools

---

  Programming language       Python
  Dashboard                  Streamlit
  Data manipulation          pandas
  Machine learning           scikit-learn
  Clustering                 K-Means
  Feature scaling            StandardScaler
  Dimensionality reduction   PCA
  Cluster evaluation         Inertia / Elbow method and Silhouette Score
  Interactive charts         Plotly Express and Plotly Graph Objects

## Project Structure

A minimal layout for the files used by the application is:

```text
SmartCart/
│
├── app.py
├── backend.py
├── smartcart_customers.csv
└── README.md
```

- `app.py` --- Streamlit interface, input forms, charts, customer
  prediction flow, marketing playbook display, and CSV export.
- `backend.py` --- preprocessing, feature engineering, encoding,
  clustering, evaluation, prediction, segment naming, and marketing
  recommendation logic.
- `smartcart_customers.csv` --- customer dataset expected for
  automatic loading. Alternatively, upload a compatible CSV in the
  dashboard.
- `README.md` --- project documentation.

The two Python files supplied for this README are named `app(2).py` and
`backend(1).py`; rename them to `app.py` and `backend.py` (or adjust the
import and run commands) when arranging the project as shown above.

## Dataset Requirements

The application expects a customer CSV with the columns used by the
backend and prediction workflow. The source dataset should include:

`MntWines` is included in the backend's list of columns to drop if
present, but it is not included in the implemented `Total_Spending`
calculation.

The CSV must use column names compatible with the code. The application
code does not include the dataset itself, so add your dataset separately
and ensure you have permission to publish it before committing it to a
public repository.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repository>.git
cd <your-repository>
```

### 2. Create and activate a virtual environment (recommended)

**Windows --- PowerShell**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Windows --- Git Bash**

```bash
python -m venv venv
source venv/Scripts/activate
```

### 3. Install dependencies

```bash
pip install streamlit pandas scikit-learn plotly
```

### 4. Add the dataset

Place `smartcart_customers.csv` in the same directory as `app.py`, or
start the dashboard and upload a compatible CSV using the sidebar.

### 5. Run the dashboard

```bash
streamlit run app.py
```

Streamlit will display a local URL in the terminal. Open that URL in
your browser.

## Using the Dashboard

1. Start the app.
2. Load the customer CSV automatically or upload it from the sidebar.
3. Choose the number of clusters with the **Number of Clusters (K)**
   slider.
4. Review the Elbow and Silhouette curves and the PCA cluster
   visualisation.
5. Enter a new customer's details in **Step 2**.
6. Select **Predict Segment & Load Playbooks**.
7. Review the predicted segment, customer-versus-segment comparison,
   all segment playbooks, radar chart, and summary table.
8. Download the clustered customer data using **Download Clustered
   Customers CSV**.
9. Expand the data pipeline section to inspect preprocessing and
   feature-engineering information.

## Current Implementation Notes

- The dashboard fits the clustering model on the currently loaded
  dataset; changing `K` triggers a new fit and resets the current
  prediction.
- Cluster IDs are generated by K-Means and are not permanent business
  labels. Their meaning can change when the data or selected `K`
  changes.
- Segment names and marketing plans are assigned by backend rules
  based on cluster statistics.
- The app keeps its working data and model artifacts in Streamlit
  session state. The supplied code does not implement a database or
  persistent prediction-history system.
- The code calculates age using the fixed expression
  `2026 - Year_Birth`; update this reference year if you want age to
  reflect a different year.
- `Total_Spending` currently sums five product-spending columns:
  fruits, fish, gold, meat, and sweets. Wine spending is not included
  in that calculation.

## Future Improvements

Possible next steps for the project include: - Add automated tests for
preprocessing, feature engineering, prediction, and recommendation
rules. - Add model and evaluation reporting across multiple datasets. -
Make the age reference year dynamic. - Review and document the spending
definition with the intended dataset/business requirements. - Add
persistent storage if prediction history is required. - Add deployment
instructions and screenshots once a hosted version is available.

*SmartCart --- Customer Segmentation & Marketing Strategy Dashboard*
