from sklearn.ensemble import RandomForestRegressor
import numpy as np

def feature_importance(df, target):
    X = df.drop(columns=[target])
    y = df[target]

    model = RandomForestRegressor(random_state=42)
    model.fit(X, y)

    importance = dict(zip(X.columns, model.feature_importances_))
    return importance