# Dataset: IBM Telco Customer Churn

Raw data is never stored in git. It lands in a Unity Catalog Volume, and notebook 01 loads it into the Bronze table.

## Source

| Item | Value |
|---|---|
| Publisher | IBM, sample data for Watson / Cloud Pak for Data |
| URL | https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv |
| License | Apache 2.0 |
| Rows | 7,043 customers, one row each |
| Columns | 21 |
| Target | `Churn`: "Yes" if the customer left within the last month |
| Volume path | `/Volumes/<catalog>/bronze/raw_data/telco_churn/Telco-Customer-Churn.csv` |

## Columns

| Group | Columns |
|---|---|
| Identifier | `customerID` |
| Demographics | `gender`, `SeniorCitizen` (0/1), `Partner`, `Dependents` |
| Account | `tenure` (months), `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges` |
| Phone services | `PhoneService`, `MultipleLines` |
| Internet services | `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` |
| Label | `Churn` |

## Known quirks

- **Blank `TotalCharges`.** Eleven customers have a single space instead of a number. All of them have `tenure` = 0, so they are brand new and have not been billed yet.
- **`TotalCharges` is text in the file.** Because of the blanks, it must be read as a string and cast later in Silver.
- **"No internet service" and "No phone service".** These appear as a third value in service columns alongside "Yes" and "No".
- **Class imbalance.** About 26.5% of customers churned. The rest stayed.

## Getting the file into the Volume

Notebook 01 downloads the file automatically when the cluster can reach GitHub. If outbound internet is blocked, upload it from your laptop instead:

```bash
curl -L -o Telco-Customer-Churn.csv \
  https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv

databricks fs cp Telco-Customer-Churn.csv \
  dbfs:/Volumes/<catalog>/bronze/raw_data/telco_churn/Telco-Customer-Churn.csv \
  --overwrite -p <your-profile>
```
