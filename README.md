# 🛍️ Customer Segmentation Using K-Means Clustering (Task 02)

This repository contains the implementation of **Task 02** as part of my **Machine Learning Internship** at **SkillCraft Technology**. The project focuses on applying Unsupervised Learning techniques to group retail customers based on their purchasing habits and income profiles.

## 📌 Project Overview
* **Organization:** SkillCraft Technology
* **Task Number:** 02
* **Problem Type:** Unsupervised Learning (Clustering)
* **Objective:** Segment customers into distinct actionable groups to assist marketing teams in targeted campaign planning.

## 📊 Dataset Features
The model clusters customers based on two principal behavioral dimensions:
1. **Annual_Income**: Total yearly earnings of the customer (in thousands).
2. **Spending_Score**: A retailer-assigned score metrics based on purchasing behavior and frequency.

## 🛠️ Tech Stack & Libraries
* **Language:** Python
* **Libraries:** 
  * `pandas` (Data structural layout and alignment)
  * `scikit-learn` (Feature scaling and clustering algorithms)
  * `matplotlib` (Elbow method and cluster mapping visual plots)

## 🚀 Machine Learning Workflow
1. **Data Definition:** Formulated a representative matrix containing customer purchase history records.
2. **Feature Optimization:** Isolated target columns and utilized `StandardScaler` to uniform-scale variances across data columns.
3. **Hyperparameter Selection (The Elbow Method):** Evaluated inertia metrics across $K$ values ranging from 1 to 10 to establish optimal cluster numbers.
4. **Model Execution:** Fitted the final `KMeans` algorithm leveraging 3 target groupings based on behavior profiles.
5. **Cluster Assessment:** Extracted natural scale cluster centers using standard inverse transform approaches.
6. **Result Storage:** Automatically saved final segmented groupings into an structured external spreadsheet dataset.

## 📈 Identified Customer Groupings
The algorithm structures observations into 3 strategic groups:
* **Cluster 0 / Group 1:** High spending patterns
* **Cluster 1 / Group 2:** Balanced/Medium spend profiles
* **Cluster 2 / Group 3:** Lower spending clusters

## 💻 How to Run This Project Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   ```
2. **Install requirements:**
   ```bash
   pip install pandas scikit-learn matplotlib
   ```
3. **Run the script:**
   ```bash
   python main.py
   ```

## 📊 Visualizations Included
The script generates two diagnostic graphs during run execution:
* **The Elbow Curve Line Graph**: Charts cluster variations against metric errors to verify correct grouping splits.
* **K-Means Scatter Map**: Color-coded visualization mapping customers and separating boundaries clearly along variance levels.

## 💾 Project Output
* Automatically saves a structured summary CSV named `customer_clusters.csv` containing final customer cluster indexes alongside raw input dimensions.
