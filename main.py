"""
Mall Customer Segmentation - Synent Technologies Internship Task 6

Run:
    python main.py

This project uses K-Means to group mall customers using Annual Income and
Spending Score. CustomerID is an identifier and is not used for clustering.
"""
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")  # Allows plots to be saved without opening a GUI window.
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "dataset" / "Mall_Customers.csv"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep")


def load_and_clean_data():
    """Load the CSV and perform basic data-quality checks."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Keep Mall_Customers.csv inside the dataset folder."
        )

    df = pd.read_csv(DATA_PATH)
    required_columns = [
        "CustomerID", "Gender", "Age",
        "Annual Income (k$)", "Spending Score (1-100)"
    ]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {missing_columns}")

    print("\n========== DATASET OVERVIEW ==========")
    print(f"Rows and columns: {df.shape}")
    print("\nFirst five rows:")
    print(df.head())
    print("\nMissing values before cleaning:")
    print(df.isnull().sum())
    print(f"\nDuplicate rows: {df.duplicated().sum()}")

    # Remove exact duplicate records, if any.
    df = df.drop_duplicates().copy()

    # Convert numeric columns safely and fill missing numeric values with median.
    numeric_columns = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())

    # Fill missing gender values with the most frequent category.
    if df["Gender"].isnull().any():
        df["Gender"] = df["Gender"].fillna(df["Gender"].mode()[0])

    print("\nMissing values after cleaning:")
    print(df.isnull().sum())
    return df


def create_eda_visualizations(df):
    """Create useful exploratory data analysis charts."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].hist(df["Age"], bins=15, edgecolor="black", alpha=0.8)
    axes[0].set_title("Customer Age Distribution")
    axes[0].set_xlabel("Age")
    axes[0].set_ylabel("Number of Customers")

    axes[1].hist(df["Annual Income (k$)"], bins=15, edgecolor="black", alpha=0.8)
    axes[1].set_title("Annual Income Distribution")
    axes[1].set_xlabel("Annual Income (k$)")
    axes[1].set_ylabel("Number of Customers")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "eda_distributions.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    gender_counts = df["Gender"].value_counts()
    plt.figure(figsize=(7, 5))
    plt.bar(gender_counts.index, gender_counts.values, edgecolor="black", alpha=0.8)
    plt.title("Customer Count by Gender")
    plt.xlabel("Gender")
    plt.ylabel("Number of Customers")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "gender_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()


def find_k_and_cluster(df):
    """
    Use the Elbow Method and silhouette score to evaluate K values.
    For this classic Mall Customers exercise, K=5 is used for the final model.
    """
    features = df[["Annual Income (k$)", "Spending Score (1-100)"]]
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)

    inertias = []
    silhouette_scores = []
    k_values = range(2, 11)

    for k in k_values:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(scaled_features)
        inertias.append(model.inertia_)
        silhouette_scores.append(silhouette_score(scaled_features, labels))

    # Save Elbow Method chart.
    plt.figure(figsize=(8, 5))
    plt.plot(list(k_values), inertias, marker="o")
    plt.title("Elbow Method for Choosing K")
    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Inertia")
    plt.xticks(list(k_values))
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "elbow_method.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Save silhouette comparison chart.
    plt.figure(figsize=(8, 5))
    plt.plot(list(k_values), silhouette_scores, marker="o")
    plt.title("Silhouette Score by Number of Clusters")
    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Silhouette Score")
    plt.xticks(list(k_values))
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "silhouette_scores.png", dpi=300, bbox_inches="tight")
    plt.close()

    # K=5 is the commonly used and interpretable solution for this dataset.
    final_k = 5
    final_model = KMeans(n_clusters=final_k, random_state=42, n_init=10)
    df = df.copy()
    df["Cluster"] = final_model.fit_predict(scaled_features)
    return df, final_k, max(silhouette_scores), final_model


def create_cluster_visualization(df):
    """Visualize customer groups using income and spending score."""
    plt.figure(figsize=(10, 7))
    sns.scatterplot(
        data=df,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        hue="Cluster",
        palette="Set1",
        s=90,
        alpha=0.85
    )
    plt.title("Mall Customer Segments using K-Means")
    plt.xlabel("Annual Income (k$)")
    plt.ylabel("Spending Score (1-100)")
    plt.legend(title="Customer Cluster")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "customer_segments.png", dpi=300, bbox_inches="tight")
    plt.close()


def create_segment_insights(df):
    """Summarize each cluster and create simple business interpretations."""
    summary = df.groupby("Cluster").agg(
        Customer_Count=("CustomerID", "count"),
        Average_Age=("Age", "mean"),
        Average_Annual_Income=("Annual Income (k$)", "mean"),
        Average_Spending_Score=("Spending Score (1-100)", "mean")
    ).round(2)

    def describe_segment(row):
        income = row["Average_Annual_Income"]
        spending = row["Average_Spending_Score"]
        if income >= 60 and spending >= 60:
            return "High-income, high-spending customers"
        if income >= 60 and spending < 40:
            return "High-income, low-spending customers"
        if income < 40 and spending >= 60:
            return "Lower-income, high-spending customers"
        if income < 40 and spending < 40:
            return "Lower-income, low-spending customers"
        return "Average-income, moderate-spending customers"

    summary["Segment_Insight"] = summary.apply(describe_segment, axis=1)
    summary.to_csv(OUTPUT_DIR / "cluster_analysis.csv", index=True)

    # Add cluster assignment to every customer record.
    df.to_csv(OUTPUT_DIR / "customer_segments.csv", index=False)

    print("\n========== CUSTOMER SEGMENT SUMMARY ==========")
    print(summary.to_string())
    print("\nSaved customer-level cluster assignments to outputs/customer_segments.csv")
    return summary


def main():
    print("MALL CUSTOMER SEGMENTATION - TASK 6")
    df = load_and_clean_data()
    create_eda_visualizations(df)

    clustered_df, final_k, best_silhouette, _ = find_k_and_cluster(df)
    create_cluster_visualization(clustered_df)
    summary = create_segment_insights(clustered_df)

    print("\n========== PROJECT RESULTS ==========")
    print(f"Number of customers analyzed: {len(clustered_df)}")
    print(f"Number of clusters used: {final_k}")
    print(f"Highest silhouette score among tested K values: {best_silhouette:.3f}")
    print(f"Cluster sizes: {clustered_df['Cluster'].value_counts().sort_index().to_dict()}")
    print("\nAll charts and result files are saved in the 'outputs' folder.")
    print("Project completed successfully!")


if __name__ == "__main__":
    main()
