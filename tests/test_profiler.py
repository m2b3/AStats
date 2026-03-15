import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest
from astats.profiler.data_profiler import profile_dataset


@pytest.fixture
def sample_df():
    np.random.seed(42)
    return pd.DataFrame({
        "normal_col":   np.random.normal(50, 10, 300),
        "skewed_col":   np.random.exponential(5, 300),
        "category_col": np.random.choice(["A", "B", "C"], 300),
        "group":        np.random.choice(["X", "Y"], 300),
    })


def test_shape(sample_df):
    p = profile_dataset(sample_df)
    assert p["shape"]["rows"] == 300
    assert p["shape"]["columns"] == 4


def test_normality_normal_col(sample_df):
    p = profile_dataset(sample_df)
    assert p["columns"]["normal_col"]["normality"]["is_normal"] is True


def test_normality_skewed_col(sample_df):
    p = profile_dataset(sample_df)
    assert p["columns"]["skewed_col"]["normality"]["is_normal"] is False


def test_categorical_role(sample_df):
    p = profile_dataset(sample_df)
    assert p["columns"]["category_col"]["role"] == "categorical"
    assert "top_values" in p["columns"]["category_col"]


def test_agent_hints_routing(sample_df):
    p = profile_dataset(sample_df)
    hints = p["agent_hints"]
    assert "normal_col" in hints["normal_columns"]
    assert "skewed_col" in hints["non_normal_columns"]
    assert "normal_col" in hints["test_routing"]["parametric_candidates"]
    assert "skewed_col" in hints["test_routing"]["nonparametric_candidates"]


def test_outlier_detection(sample_df):
    p = profile_dataset(sample_df)
    assert "outlier_count" in p["columns"]["normal_col"]["outliers"]


def test_variance_homogeneity_with_group(sample_df):
    p = profile_dataset(sample_df, group_col="group")
    assert "variance_homogeneity" in p["columns"]["normal_col"]
    assert "equal_variance" in p["columns"]["normal_col"]["variance_homogeneity"]


def test_missing_values(sample_df):
    sample_df.loc[:10, "normal_col"] = None
    p = profile_dataset(sample_df)
    assert p["columns"]["normal_col"]["missing"] == 11