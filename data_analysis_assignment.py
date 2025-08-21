# data_analysis_assignment.py
# -------------------------------------------------
# Data Analysis with Pandas & Matplotlib (Iris dataset fallback)
# Runs end-to-end: load -> explore -> analyze -> visualize, with error handling.

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

def main():
    sns.set(style="whitegrid")

    # -------------------------
    # Task 1: Load and Explore the Dataset
    # -------------------------
    try:
        df = pd.read_csv("dataset.csv")  # replace with your own CSV file if available
        print("Dataset loaded from CSV file.")
    except FileNotFoundError:
        print("CSV file not found. Loading Iris dataset instead...")
        iris = load_iris()
        df = pd.DataFrame(iris.data, columns=iris.feature_names)
        df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

    print("First 5 rows of the dataset:")
    print(df.head())

    print("\nDataset Info:")
    print(df.info())

    print("\nMissing Values:")
    print(df.isnull().sum())

    # -------------------------
    # Task 2: Basic Data Analysis
    # -------------------------
    print("\nBasic Statistics:")
    print(df.describe())

    if "species" in df.columns:
        group_means = df.groupby('species').mean(numeric_only=True)
        print("\nMean of features grouped by species:")
        print(group_means)

    # -------------------------
    # Task 3: Data Visualization
    # -------------------------

    # 1. Line chart
    plt.figure(figsize=(8,5))
    plt.plot(df.index, df[df.columns[2]], label=df.columns[2])
    plt.title("Line Chart: " + df.columns[2] + " Across Samples")
    plt.xlabel("Sample Index")
    plt.ylabel(df.columns[2])
    plt.legend()
    plt.tight_layout()
    plt.savefig("plot_line.png")
    plt.close()

    # 2. Bar chart
    if "species" in df.columns:
        plt.figure(figsize=(8,5))
        sns.barplot(x='species', y=df.columns[2], data=df, ci=None)
        plt.title("Bar Chart: Average " + df.columns[2] + " per Species")
        plt.xlabel("Species")
        plt.ylabel("Average " + df.columns[2])
        plt.tight_layout()
        plt.savefig("plot_bar.png")
        plt.close()

    # 3. Histogram
    plt.figure(figsize=(8,5))
    plt.hist(df[df.columns[0]], bins=15, edgecolor='black')
    plt.title("Histogram: " + df.columns[0] + " Distribution")
    plt.xlabel(df.columns[0])
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig("plot_hist.png")
    plt.close()

    # 4. Scatter plot
    plt.figure(figsize=(8,5))
    if "species" in df.columns:
        sns.scatterplot(x=df.columns[0], y=df.columns[1], hue='species', data=df)
    else:
        sns.scatterplot(x=df.columns[0], y=df.columns[1], data=df)
    plt.title("Scatter Plot: " + df.columns[0] + " vs " + df.columns[1])
    plt.xlabel(df.columns[0])
    plt.ylabel(df.columns[1])
    plt.tight_layout()
    plt.savefig("plot_scatter.png")
    plt.close()

    print("\nSaved figures: plot_line.png, plot_bar.png, plot_hist.png, plot_scatter.png")

if __name__ == "__main__":
    main()
