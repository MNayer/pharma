import pandas as pd
import sklearn.metrics
import autosklearn.regression
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import plotly.express as px


def group_split(X, y, groups, random_state):
    unique_groups = np.unique(groups)

    train_groups, test_groups = train_test_split(
        unique_groups,
        test_size=0.2,
        random_state=42
    )

    train_mask = np.isin(groups, train_groups)
    test_mask = np.isin(groups, test_groups)

    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]

    return X_train, y_train, X_test, y_test


def main():
    df = pd.read_csv("./data/hypothetical_patients_PIP_comb-2.csv")

    target_col = "GFRCG"
    time_col = "TIME"
    group_col = "ID"

    ## Plot
    #df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    #df_plot = df.dropna(subset=[target_col, group_col, time_col])
    #fig = px.scatter(
    #    df_plot,
    #    x=time_col,
    #    y=target_col,
    #    color=group_col,          # jede ID eigene Farbe
    #    title="target über TIME nach ID",
    #    labels={time_col: "Time", target_col: "Target", group_col: "Subject-ID"}
    #)
    #fig.show()

    X = df.drop(columns=[target_col, group_col]).to_numpy()
    y = df[target_col].to_numpy()
    groups = df[group_col]

    X_train, y_train, X_test, y_test = group_split(X, y, groups, 42)

    automl = autosklearn.regression.AutoSklearnRegressor(
        time_left_for_this_task=120,
        per_run_time_limit=30,
        tmp_folder="./tmp",
    )
    automl.fit(X_train, y_train)

    y_pred = automl.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    print("MAE:", mae)


if __name__ == "__main__":
    main()
