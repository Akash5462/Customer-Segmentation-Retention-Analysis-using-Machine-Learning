import pandas as pd
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("data/Telco-Customer-Churn.csv")

# Convert TotalCharges to numeric
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Drop missing values
df.dropna(inplace=True)

# Encode Churn
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# Segmentation features
seg_features = df[['tenure', 'MonthlyCharges', 'TotalCharges']]

# Scaling
scaler = StandardScaler()
seg_scaled = scaler.fit_transform(seg_features)

# Save cleaned segmentation data
seg_df = pd.DataFrame(seg_scaled, columns=seg_features.columns)
seg_df.to_csv("data/segmentation_data.csv", index=False)

print("Preprocessing completed successfully")
