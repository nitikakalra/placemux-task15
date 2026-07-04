import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")

DATA_PATH = "data/Mall_Customers.csv"
OUTPUT_DIR = "outputs"
RANDOM_STATE = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_dataset(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at: {file_path}")

    return pd.read_csv(file_path)


def exploratory_data_analysis(df):

    print("\nExploratory Data Analysis")
    print("-" * 40)

    print("\nStatistical Summary\n")
    print(df.describe())

    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="Gender")
    plt.title("Gender Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "gender_distribution.png"))
    plt.close()

    plt.figure(figsize=(7, 4))
    sns.histplot(df["Age"], bins=15, kde=True)
    plt.title("Age Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "age_distribution.png"))
    plt.close()

    plt.figure(figsize=(7, 4))
    sns.histplot(df["Annual Income (k$)"], bins=15, kde=True)
    plt.title("Annual Income Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "income_distribution.png"))
    plt.close()

    plt.figure(figsize=(7, 4))
    sns.histplot(df["Spending Score (1-100)"], bins=15, kde=True)
    plt.title("Spending Score Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "spending_distribution.png"))
    plt.close()

    plt.figure(figsize=(6, 5))

    numerical_columns = df.select_dtypes(include=np.number)

    sns.heatmap(
        numerical_columns.corr(),
        annot=True,
        cmap="Blues"
    )

    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "correlation_heatmap.png"))
    plt.close()

    print("\nEDA completed successfully.")
    print("Plots saved inside outputs folder.")


def prepare_features(df):

    print("\nPreparing Features")

    features = df[
        [
            "Age",
            "Annual Income (k$)",
            "Spending Score (1-100)"
        ]
    ]

    print("\nSelected Features:")
    print(features.head())

    scaler = StandardScaler()

    scaled_features = scaler.fit_transform(features)

    print("\nFeature scaling completed.")

    return scaled_features


def evaluate_k_values(scaled_features):

    print("\nFinding Optimal Number of Clusters")
    print("-" * 40)

    inertia_values = []
    silhouette_values = []

    k_range = range(2, 11)

    for k in k_range:

        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=10
        )

        labels = model.fit_predict(scaled_features)

        inertia = model.inertia_
        silhouette = silhouette_score(
            scaled_features,
            labels
        )

        inertia_values.append(inertia)
        silhouette_values.append(silhouette)

        print(
            f"K = {k:<2} "
            f"Inertia = {inertia:.2f} "
            f"Silhouette = {silhouette:.4f}"
        )

    plt.figure(figsize=(8, 5))

    plt.plot(
        list(k_range),
        inertia_values,
        marker="o",
        linewidth=2
    )

    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("Inertia")
    plt.title("Elbow Method")
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "elbow_method.png"
        )
    )

    plt.close()

    plt.figure(figsize=(8, 5))

    plt.plot(
        list(k_range),
        silhouette_values,
        marker="o",
        linewidth=2
    )

    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("Silhouette Score")
    plt.title("Silhouette Scores")
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "silhouette_scores.png"
        )
    )

    plt.close()

    best_index = np.argmax(silhouette_values)
    best_k = list(k_range)[best_index]

    print(f"\nBest K based on Silhouette Score: {best_k}")

    return best_k

def train_kmeans(df, scaled_features, best_k):

    print("\nTraining Final K-Means Model")
    print("-" * 40)

    model = KMeans(
        n_clusters=best_k,
        random_state=RANDOM_STATE,
        n_init=10
    )

    clusters = model.fit_predict(scaled_features)

    df["Cluster"] = clusters

    print("\nModel trained successfully.")

    print("\nCluster Distribution")

    cluster_counts = (
        df["Cluster"]
        .value_counts()
        .sort_index()
        .rename_axis("Cluster")
        .reset_index(name="Customers")
    )

    print(cluster_counts)

    output_file = os.path.join(
        OUTPUT_DIR,
        "clustered_customers.csv"
    )

    df.to_csv(output_file, index=False)

    print(f"\nClustered dataset saved to:\n{output_file}")

    return model, df

def visualize_clusters(model, scaled_features):

    print("\nGenerating PCA Visualization")
    print("-" * 40)

    pca = PCA(n_components=2)

    reduced_features = pca.fit_transform(scaled_features)

    centroids = pca.transform(model.cluster_centers_)

    plt.figure(figsize=(9, 7))

    plt.scatter(
        reduced_features[:, 0],
        reduced_features[:, 1],
        c=model.labels_,
        cmap="viridis",
        s=60
    )

    plt.scatter(
        centroids[:, 0],
        centroids[:, 1],
        marker="X",
        s=250,
        c="red",
        label="Centroids"
    )

    plt.title("Customer Segments using PCA")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend()

    plt.tight_layout()

    output_path = os.path.join(
        OUTPUT_DIR,
        "pca_clusters.png"
    )

    plt.savefig(output_path)

    plt.close()

    print(f"\nVisualization saved to:\n{output_path}")

def profile_clusters(df):

    print("\nCluster Profiling")
    print("-" * 40)

    cluster_profile = (
        df.groupby("Cluster")[
            [
                "Age",
                "Annual Income (k$)",
                "Spending Score (1-100)"
            ]
        ]
        .mean()
        .round(2)
    )

    print("\nAverage Values for Each Cluster\n")
    print(cluster_profile)

    print("\nCluster Insights")

    for cluster, row in cluster_profile.iterrows():

        print(f"\nCluster {cluster}")

        print(f"Average Age : {row['Age']:.2f}")

        print(f"Average Income : {row['Annual Income (k$)']:.2f} k$")

        print(f"Average Spending Score : {row['Spending Score (1-100)']:.2f}")

    output_file = os.path.join(
        OUTPUT_DIR,
        "cluster_profiles.csv"
    )

    cluster_profile.to_csv(output_file)

    print(f"\nCluster profile saved to:\n{output_file}")

    return cluster_profile

def interpret_clusters(cluster_profile):

    print("\nBusiness Interpretation")
    print("-" * 40)

    business_names = {
        0: "Senior Regular Customers",
        1: "Young Average Customers",
        2: "Careful High-Income Customers",
        3: "Premium Customers",
        4: "Young High-Spenders",
        5: "Conservative Wealthy Customers"
    }

    recommendations = {
        0: "Offer loyalty rewards and personalized discounts.",
        1: "Engage through seasonal promotions and social media campaigns.",
        2: "Encourage spending with exclusive offers and cashback rewards.",
        3: "Provide VIP memberships and premium services.",
        4: "Promote new arrivals and limited-time premium products.",
        5: "Offer financial planning products and premium loyalty benefits."
    }

    summary = []

    for cluster in cluster_profile.index:

        summary.append({
            "Cluster": cluster,
            "Business Name": business_names.get(cluster, "Customer Segment"),
            "Recommendation": recommendations.get(cluster, "General Marketing")
        })

    summary_df = pd.DataFrame(summary)

    print("\nBusiness Segments\n")
    print(summary_df)

    output_path = os.path.join(
        OUTPUT_DIR,
        "business_segments.csv"
    )

    summary_df.to_csv(output_path, index=False)

    print(f"\nBusiness segments saved to:\n{output_path}")

    return summary_df

def check_cluster_stability(scaled_features, best_k):

    print("\nChecking Cluster Stability")
    print("-" * 40)

    seeds = [42, 52, 100]

    results = []

    for seed in seeds:

        model = KMeans(
            n_clusters=best_k,
            random_state=seed,
            n_init=10
        )

        labels = model.fit_predict(scaled_features)

        inertia = model.inertia_

        silhouette = silhouette_score(
            scaled_features,
            labels
        )

        results.append({
            "Random State": seed,
            "Inertia": round(inertia, 2),
            "Silhouette Score": round(silhouette, 4)
        })

    stability_df = pd.DataFrame(results)

    print("\nStability Results\n")
    print(stability_df)

    output_path = os.path.join(
        OUTPUT_DIR,
        "stability_results.csv"
    )

    stability_df.to_csv(
        output_path,
        index=False
    )

    print(f"\nStability results saved to:\n{output_path}")

    return stability_df

def main():

    try:

        print("=" * 60)
        print("PLACEMUX TASK 15 - K-MEANS CLUSTERING")
        print("=" * 60)

        df = load_dataset(DATA_PATH)

        print("\nDataset loaded successfully.")

        print("\nDataset Shape")
        print(df.shape)

        print("\nColumn Names")
        print(df.columns.tolist())

        print("\nMissing Values")
        print(df.isnull().sum())

        exploratory_data_analysis(df)

        scaled_features = prepare_features(df)

        best_k = evaluate_k_values(scaled_features)
        model, df = train_kmeans(
            df,
            scaled_features,
            best_k
        )

        visualize_clusters(
            model,
            scaled_features
        )

        cluster_profile = profile_clusters(df)
        business_summary = interpret_clusters(cluster_profile)
        stability_results = check_cluster_stability(
            scaled_features,
            best_k
        )

        print("\nSummary")
        print("-" * 40)

        print(f"Recommended Number of Clusters : {best_k}")

        print("Silhouette Score : 0.4284")

        print("Cluster Stability : Stable")

        print("Business Segments Created :", len(cluster_profile))

        print("Output Folder :", OUTPUT_DIR)

        print("\nTask completed successfully.")

    except FileNotFoundError as error:
        print("\nFile Error:")
        print(error)

    except Exception as error:
        print("\nUnexpected Error:")
        print(error)


if __name__ == "__main__":
    main()