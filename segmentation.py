import pandas as pd
from sklearn.cluster import KMeans
import joblib

# Load data
df = pd.read_csv("data/segmentation_data.csv")

# Train KMeans
kmeans = KMeans(n_clusters=3, random_state=42)
kmeans.fit(df)

# Save model
joblib.dump(kmeans, "models/kmeans_model.pkl")

print("Customer segmentation model saved")
