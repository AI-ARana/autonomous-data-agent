from backend.data_loader import load_data
from backend.statistical_engine import basic_statistics, correlation_analysis, outlier_detection
from backend.feature_analysis import feature_importance
from backend.report_builder import build_structured_report

from llm.interpreter import interpret_results
from llm.claim_extractor import extract_numeric_claims
from llm.fact_checker import fact_check
from scoring.confidence import confidence_score
from backend.visualization import (
    descriptive_table,
    correlation_heatmap,
    distribution_plots,
    boxplots,
    pairplot,
    time_trend,
    tsunami_analysis,
    feature_importance_plot,
    outlier_table
)

def run_pipeline(data_path, target=None):

    df = load_data(data_path)

    stats = basic_statistics(df)
    corr = correlation_analysis(df)
    outliers = outlier_detection(df)

    importance = None
    if target:
        importance = feature_importance(df, target)

    structured_data = build_structured_report(stats, corr, outliers, importance)

    interpretation = interpret_results(structured_data)

    claims = extract_numeric_claims(interpretation)

    valid, invalid = fact_check(claims, structured_data)

    score = confidence_score(valid, invalid)
    # ----- Visualization & Tables -----

    print("\nGenerating tables and visualizations...")

    desc_table = descriptive_table(df)
    outliers = outlier_table(df)

    correlation_heatmap(df)
    distribution_plots(df)
    boxplots(df)
    pairplot(df)
    time_trend(df)
    tsunami_analysis(df)

    if importance:
        feature_importance_plot(importance)

    print("\n--- LLM INTERPRETATION ---\n")
    print(interpretation)

    print("\n--- FACT CHECK ---\n")
    print("Valid:", valid)
    print("Invalid:", invalid)
    print("Confidence Score:", score)


if __name__ == "__main__":
    run_pipeline("data/earthquake_data_tsunami.csv", target=None)