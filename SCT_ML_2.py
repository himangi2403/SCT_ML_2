# ============================================================
# TASK 02 - CUSTOMER SEGMENTATION USING K-MEANS CLUSTERING
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# ------------------------------------------------------------
# 1. CREATE CUSTOMER DATASET
# ------------------------------------------------------------

# Sample retail customer purchase history
# This allows the program to run without downloading a dataset.

data = {
    "CustomerID": [
        1, 2, 3, 4, 5,
        6, 7, 8, 9, 10,
        11, 12, 13, 14, 15,
        16, 17, 18, 19, 20
    ],

    "Annual_Income": [
        15, 16, 17, 18, 20,
        40, 42, 45, 48, 50,
        65, 68, 70, 72, 75,
        90, 95, 100, 105, 110
    ],

    "Spending_Score": [
        80, 85, 78, 90, 82,
        65, 70, 68, 72, 66,
        50, 55, 48, 52, 45,
        25, 30, 20, 28, 22
    ]
}

df = pd.DataFrame(data)


# ------------------------------------------------------------
# 2. DISPLAY DATASET
# ------------------------------------------------------------

print("\n================ CUSTOMER DATASET ================\n")
print(df)


# ------------------------------------------------------------
# 3. SELECT FEATURES FOR CLUSTERING
# ------------------------------------------------------------

X = df[["Annual_Income", "Spending_Score"]]


# ------------------------------------------------------------
# 4. STANDARDIZE THE DATA
# ------------------------------------------------------------

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


# ------------------------------------------------------------
# 5. FIND OPTIMAL NUMBER OF CLUSTERS USING ELBOW METHOD
# ------------------------------------------------------------

inertia = []

for k in range(1, 11):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled)

    inertia.append(kmeans.inertia_)


# ------------------------------------------------------------
# 6. DISPLAY ELBOW GRAPH
# ------------------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, 11),
    inertia,
    marker="o"
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method for Optimal K")

plt.xticks(range(1, 11))

plt.grid(True)

plt.tight_layout()

plt.show()


# ------------------------------------------------------------
# 7. APPLY K-MEANS CLUSTERING
# ------------------------------------------------------------

# We select 3 customer groups:
# 1. High spending
# 2. Medium spending
# 3. Low spending

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_scaled)


# ------------------------------------------------------------
# 8. ADD CLUSTER LABELS TO DATASET
# ------------------------------------------------------------

df["Cluster"] = clusters


# ------------------------------------------------------------
# 9. DISPLAY CLUSTERED CUSTOMERS
# ------------------------------------------------------------

print("\n================ CLUSTERED CUSTOMERS ================\n")

print(df.sort_values("Cluster"))


# ------------------------------------------------------------
# 10. DISPLAY NUMBER OF CUSTOMERS IN EACH CLUSTER
# ------------------------------------------------------------

print("\n================ CUSTOMERS PER CLUSTER ================\n")

print(df["Cluster"].value_counts().sort_index())


# ------------------------------------------------------------
# 11. DISPLAY CLUSTER CENTERS
# ------------------------------------------------------------

centers_scaled = kmeans.cluster_centers_

centers = scaler.inverse_transform(centers_scaled)

cluster_centers = pd.DataFrame(
    centers,
    columns=["Annual_Income", "Spending_Score"]
)

print("\n================ CLUSTER CENTERS ================\n")

print(cluster_centers)


# ------------------------------------------------------------
# 12. VISUALIZE CUSTOMER CLUSTERS
# ------------------------------------------------------------

plt.figure(figsize=(9, 6))

for cluster in range(3):

    cluster_data = df[df["Cluster"] == cluster]

    plt.scatter(
        cluster_data["Annual_Income"],
        cluster_data["Spending_Score"],
        label=f"Cluster {cluster}"
    )


plt.xlabel("Annual Income (in thousands)")
plt.ylabel("Spending Score")
plt.title("Customer Segmentation using K-Means")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.show()


# ------------------------------------------------------------
# 13. SAVE RESULTS TO CSV
# ------------------------------------------------------------

df.to_csv(
    "customer_clusters.csv",
    index=False
)

print("\nCustomer clustering results saved as:")
print("customer_clusters.csv")


# ------------------------------------------------------------
# 14. FINAL MESSAGE
# ------------------------------------------------------------

print("\n======================================================")
print(" TASK 02 COMPLETED SUCCESSFULLY")
print("======================================================")