from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import MinMaxScaler, StandardScaler


class MzansiPreprocessor:
    def __init__(self, df):
        self.df = df.copy()
        self.scaler = None

    def handle_scale_dominance(self, features, method="standard"):
        """Scale selected columns so large numeric ranges do not dominate."""
        features = list(features)
        if not features:
            raise ValueError("At least one feature must be provided for scaling.")
        missing = [feature for feature in features if feature not in self.df.columns]
        if missing:
            raise KeyError(f"Features not found in dataframe: {missing}")

        normalized_method = method.lower()
        if normalized_method == "standard":
            self.scaler = StandardScaler()
        elif normalized_method in {"minmax", "min-max"}:
            self.scaler = MinMaxScaler()
        else:
            raise ValueError(
                "method must be either 'standard' or 'minmax'."
            )

        scaled_values = self.scaler.fit_transform(self.df[features])
        self.df[features] = scaled_values
        return self.df.copy()

    def evaluate_distance_metrics(self, features):
        """Return full pairwise Euclidean and Manhattan distance matrices."""
        features = list(features)
        if not features:
            raise ValueError("At least one feature must be provided for distances.")
        missing = [feature for feature in features if feature not in self.df.columns]
        if missing:
            raise KeyError(f"Features not found in dataframe: {missing}")

        values = self.df[features]
        if values.isnull().any().any():
            raise ValueError("Distance features must not contain null values.")

        return {
            "euclidean": pairwise_distances(values, metric="euclidean"),
            "manhattan": pairwise_distances(values, metric="manhattan"),
        }

    def filter_redundancy(self, features, var_threshold=0.01, corr_threshold=0.95):
        """Drop near-constant features, then one feature per highly correlated pair."""
        features = list(features)
        if not features:
            raise ValueError("At least one feature must be provided for filtering.")
        if not 0 <= corr_threshold <= 1:
            raise ValueError("corr_threshold must be between 0 and 1.")
        missing = [feature for feature in features if feature not in self.df.columns]
        if missing:
            raise KeyError(f"Features not found in dataframe: {missing}")

        values = self.df[features]
        if values.isnull().any().any():
            raise ValueError("Features must not contain null values before filtering.")

        variance_filter = VarianceThreshold(threshold=var_threshold)
        variance_filter.fit(values)
        retained = [
            feature
            for feature, keep in zip(features, variance_filter.get_support())
            if keep
        ]
        if not retained:
            raise ValueError(
                "Variance threshold removed every feature; lower var_threshold."
            )

        correlation = self.df[retained].corr().abs()
        upper_triangle = correlation.where(
            np.triu(np.ones(correlation.shape, dtype=bool), k=1)
        )
        dropped = [
            column
            for column in upper_triangle.columns
            if (upper_triangle[column] > corr_threshold).any()
        ]
        return [feature for feature in retained if feature not in dropped]


def run_pipeline(csv_path="mzansi_customers.csv"):
    """Load, preprocess, validate, and report the model-ready feature space."""
    data_path = Path(csv_path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"{data_path} was not found. Run generate_mzansi_data.py first."
        )

    raw_df = pd.read_csv(data_path)
    if raw_df.empty:
        raise ValueError("The input customer dataset is empty.")

    numeric_features = raw_df.select_dtypes(include=np.number).columns.tolist()
    if not numeric_features:
        raise ValueError("The input dataset has no numeric features.")

    # Impute missing numeric values from their training-data medians.
    numeric_df = raw_df[numeric_features].copy()
    numeric_df = numeric_df.fillna(numeric_df.median())
    if numeric_df.isnull().any().any():
        raise AssertionError("Critical numeric features contain nulls after imputation.")

    categorical = raw_df.select_dtypes(exclude=np.number).drop(
        columns=["customer_id"], errors="ignore"
    )
    encoded_df = pd.concat(
        [numeric_df, pd.get_dummies(categorical, dtype=float)], axis=1
    )

    preprocessor = MzansiPreprocessor(encoded_df)
    model_features = encoded_df.columns.tolist()
    retained_features = preprocessor.filter_redundancy(
        model_features, var_threshold=0.01, corr_threshold=0.95
    )
    scaled_df = preprocessor.handle_scale_dominance(
        retained_features, method="standard"
    )
    distances = preprocessor.evaluate_distance_metrics(retained_features)
    output_df = scaled_df[retained_features].copy()

    if output_df.isnull().any().any():
        raise AssertionError("Null values remain in the final numeric feature space.")
    if output_df.shape[0] != raw_df.shape[0] or output_df.shape[1] == 0:
        raise AssertionError(
            "Unexpected output shape: "
            f"{output_df.shape}, expected {raw_df.shape[0]} rows and at least one feature."
        )
    expected_distance_shape = (raw_df.shape[0], raw_df.shape[0])
    if any(matrix.shape != expected_distance_shape for matrix in distances.values()):
        raise AssertionError("Distance matrices do not match the dataset row count.")

    print(f"Input dataset shape: {raw_df.shape}")
    print(f"Scaled feature count: {len(model_features)}")
    print(f"Retained feature count: {len(retained_features)}")
    print(f"Model-ready feature shape: {output_df.shape}")
    print(f"Euclidean distance matrix shape: {distances['euclidean'].shape}")
    print(f"Manhattan distance matrix shape: {distances['manhattan'].shape}")

    return output_df, distances, retained_features


if __name__ == "__main__":
    run_pipeline()
