import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class SentinelToNaN(BaseEstimator, TransformerMixin):
    """
    Replace known sentinel values with NaN in selected DataFrame columns.
    """

    def __init__(self, columns=None, sentinel_value=-1):
        self.columns = columns
        self.sentinel_value = sentinel_value

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        for column in self.columns:
            X[column] = X[column].replace(
                self.sentinel_value,
                np.nan
            )

        return X