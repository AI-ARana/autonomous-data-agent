import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def save_fig(name):
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/{name}.png", dpi=300)
    plt.close()


def descriptive_table(df):
    desc = df.describe().T
    desc["skew"] = df.skew()
    desc["kurtosis"] = df.kurt()
    desc.to_csv(f"{OUTPUT_DIR}/descriptive_statistics.csv")
    return desc


def correlation_heatmap(df):
    plt.figure(figsize=(12, 10))
    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, annot=False, cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap")
    save_fig("correlation_heatmap")


def distribution_plots(df):
    numeric_cols = df.select_dtypes(include=np.number).columns

    for col in numeric_cols:
        plt.figure(figsize=(6, 4))
        sns.histplot(df[col], kde=True)
        plt.title(f"Distribution of {col}")
        save_fig(f"distribution_{col}")


def boxplots(df):
    numeric_cols = df.select_dtypes(include=np.number).columns

    for col in numeric_cols:
        plt.figure(figsize=(6, 4))
        sns.boxplot(x=df[col])
        plt.title(f"Boxplot of {col}")
        save_fig(f"boxplot_{col}")


def pairplot(df):
    numeric_df = df.select_dtypes(include=np.number)
    sns.pairplot(numeric_df.sample(min(300, len(numeric_df))))
    plt.savefig(f"{OUTPUT_DIR}/pairplot.png", dpi=300)
    plt.close()


def time_trend(df):
    if "Year" in df.columns:
        yearly = df.groupby("Year").mean(numeric_only=True)
        yearly.plot(figsize=(12, 6))
        plt.title("Yearly Trend of Numeric Variables")
        save_fig("yearly_trend")


def tsunami_analysis(df):
    if "tsunami" in df.columns:
        plt.figure(figsize=(6, 4))
        sns.countplot(x="tsunami", data=df)
        plt.title("Tsunami Occurrence Distribution")
        save_fig("tsunami_distribution")


def feature_importance_plot(importance_dict):
    if importance_dict:
        imp = pd.Series(importance_dict).sort_values(ascending=False)

        plt.figure(figsize=(8, 5))
        imp.plot(kind="bar")
        plt.title("Feature Importance")
        save_fig("feature_importance")


def outlier_table(df):
    z_scores = np.abs((df - df.mean()) / df.std())
    outliers = (z_scores > 3).sum()
    outliers.to_csv(f"{OUTPUT_DIR}/outlier_summary.csv")
    return outliers