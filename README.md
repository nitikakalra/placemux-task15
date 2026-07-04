# PlaceMux Task 15 – K-Means Clustering

## Overview

This project demonstrates customer segmentation using the K-Means clustering algorithm on the Mall Customers dataset. The objective is to identify natural customer groups based on their age, annual income, and spending score, evaluate the clustering quality, interpret each cluster in business terms, and recommend suitable business actions.

The project follows the Task 15 requirements of the PlaceMux AI/ML Developer Phase 1 Industry Immersion program.

---

## Objectives

* Perform customer segmentation using K-Means clustering.
* Determine the optimal number of clusters using the Elbow Method and Silhouette Score.
* Visualize customer clusters using Principal Component Analysis (PCA).
* Profile each cluster based on customer characteristics.
* Assign meaningful business names to each customer segment.
* Recommend business strategies for every customer segment.
* Evaluate clustering stability using multiple random seeds.

---

## Technologies Used

* Python
* NumPy
* Pandas
* Matplotlib
* Seaborn
* Scikit-learn

---

## Dataset

**Dataset:** Mall Customers Dataset

Features used for clustering:

* Age
* Annual Income (k$)
* Spending Score (1–100)

The `CustomerID` column was used only as an identifier and was excluded from clustering.

---

## Project Structure

```text
placemux-task-15/
│
├── data/
│   └── Mall_Customers.csv
│
├── outputs/
│   ├── age_distribution.png
│   ├── business_segments.csv
│   ├── clustered_customers.csv
│   ├── cluster_profiles.csv
│   ├── correlation_heatmap.png
│   ├── elbow_method.png
│   ├── gender_distribution.png
│   ├── income_distribution.png
│   ├── pca_clusters.png
│   ├── silhouette_scores.png
│   ├── spending_distribution.png
│   └── stability_results.csv
│
├── main.py
├── requirements.txt
└── README.md
```

---

## Workflow

1. Load the dataset.
2. Perform exploratory data analysis.
3. Select clustering features.
4. Standardize the data.
5. Evaluate different values of K using:

   * Elbow Method
   * Silhouette Score
6. Train the final K-Means model.
7. Generate PCA visualization.
8. Profile customer clusters.
9. Interpret clusters in business terms.
10. Check clustering stability using multiple random states.
11. Export results and visualizations.

---

## Results

* Optimal number of clusters: **6**
* Best Silhouette Score: **0.4284**
* Stable clustering observed across multiple random states.
* Six customer segments identified and interpreted with business recommendations.

---

## Output Files

The project generates:

* Customer distribution plots
* Correlation heatmap
* Elbow curve
* Silhouette score graph
* PCA cluster visualization
* Clustered customer dataset
* Cluster profile summary
* Business segment summary
* Stability analysis report

---

## Business Segments

The identified customer segments include:

* Senior Regular Customers
* Young Average Customers
* Careful High-Income Customers
* Premium Customers
* Young High-Spenders
* Conservative Wealthy Customers

Each segment includes a business recommendation to support marketing and customer engagement strategies.

---

## Future Improvements

* Automatic selection of the optimal number of clusters.
* Comparison with Hierarchical Clustering and DBSCAN.
* Interactive dashboard for cluster visualization.
* Deployment using Flask or FastAPI.
* Real-time customer segmentation API.

---

## Conclusion

This project successfully applies K-Means clustering to discover meaningful customer segments. The clustering quality was evaluated using standard metrics, validated across different random seeds, and interpreted into actionable business insights. The implementation demonstrates how unsupervised learning can support customer analysis and data-driven business decisions.
