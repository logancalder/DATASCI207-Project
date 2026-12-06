"""Training-fitted imputation, scaling, and categorical encoding."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .features import BINARY_COLUMNS, CATEGORICAL_COLUMNS, NUMERIC_COLUMNS


def _as_float(values):
    """Keep imputed binary columns numeric even when their input dtype is object."""
    return values.astype(float)


def make_preprocessor(*, scale_numeric: bool = True) -> ColumnTransformer:
    """Build an unfitted preprocessor; fit only on the training partition.

    Numeric: median imputation and optional standardization (mean 0, variance 1).
    Binary: most-frequent imputation, retaining 0/1 values without scaling.
    Categorical: a missing category and one-hot encoding; unseen categories
    produce all-zero indicators for that feature. Returns a dense DataFrame.
    Disable scaling for tree models. Extra input columns, including targets,
    are dropped; all named input features must be present.
    """
    numeric_steps = [
        ("impute", SimpleImputer(
            missing_values=pd.NA, strategy="median", keep_empty_features=True,
        )),
    ]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))

    categorical = Pipeline([
        ("impute", SimpleImputer(
            missing_values=pd.NA, strategy="constant", fill_value="missing",
            keep_empty_features=True,
        )),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), NUMERIC_COLUMNS),
        ("binary", Pipeline([
            ("impute", SimpleImputer(
                missing_values=pd.NA, strategy="most_frequent", keep_empty_features=True,
            )),
            ("as_float", FunctionTransformer(_as_float, feature_names_out="one-to-one")),
        ]), BINARY_COLUMNS),
        ("categorical", categorical, CATEGORICAL_COLUMNS),
    ], remainder="drop").set_output(transform="pandas")
