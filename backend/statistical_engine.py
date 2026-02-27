import pandas as pd
import numpy as np
from scipy import stats

def basic_statistics(df: pd.DataFrame) -> dict:
    numeric_df = df.select_dtypes(include=np.number)

    stats_summary = {
        "mean": numeric_df.mean().to_dict(),
        "median": numeric_df.median().to_dict(),
        "std": numeric_df.std().to_dict(),
        "min": numeric_df.min().to_dict(),
        "max": numeric_df.max().to_dict(),
        "skewness": numeric_df.skew().to_dict(),
        "kurtosis": numeric_df.kurt().to_dict(),
    }

    return stats_summary


def correlation_analysis(df: pd.DataFrame) -> dict:
    numeric_df = df.select_dtypes(include=np.number)
    corr = numeric_df.corr()
    return corr.to_dict()


def outlier_detection(df: pd.DataFrame) -> dict:
    numeric_df = df.select_dtypes(include=np.number)
    outliers = {}

    for col in numeric_df.columns:
        z_scores = np.abs(stats.zscore(numeric_df[col].dropna()))
        outliers[col] = int((z_scores > 3).sum())

    return outliers