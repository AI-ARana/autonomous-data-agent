import json

def build_structured_report(stats, corr, outliers, importance=None):
    return {
        "descriptive_statistics": stats,
        "correlation_matrix": corr,
        "outlier_summary": outliers,
        "feature_importance": importance
    }