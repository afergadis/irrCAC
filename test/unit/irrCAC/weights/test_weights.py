import numpy as np
import pandas as pd
import pytest

from irrCAC.weights import Weights


@pytest.fixture(scope="session")
def weights():
    return Weights([1, 2, 3])


def test_init_with_ndarray():
    w = Weights(np.array([1, 2, 3]))
    assert len(w.categ_vec) == 3


def test_init_with_df():
    data = {"r1": [1, 1, 2], "r2": [1, 2, 2], "r3": [1, 1, 1]}
    df = pd.DataFrame(data)
    w = Weights(df)
    assert len(w.categ_vec) == 3


def test_init_with_categorical():
    w = Weights(["a", "b", "c"])
    assert len(w.categ_vec) == 3


def test_init_exception():
    with pytest.raises(ValueError):
        _ = Weights("abc")


def test_identity(weights):
    expected_weights = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    identity_weights = np.round(weights["identity"], 3)
    np.testing.assert_array_equal(expected_weights, identity_weights)


def test_bipolar(weights):
    expected_weights = np.array([[1, 0.667, 0], [0.667, 1, 0.667], [0, 0.667, 1]])
    bipolar_weights = np.round(weights["bipolar"], 3)
    np.testing.assert_array_equal(expected_weights, bipolar_weights)


def test_circular(weights):
    expected_weights = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    circular_weights = np.round(weights["circular"], 3)
    np.testing.assert_array_equal(expected_weights, circular_weights)


def test_linear(weights):
    expected_weights = np.array([[1.0, 0.5, 0.0], [0.5, 1.0, 0.5], [0.0, 0.5, 1.0]])
    linear_weights = np.round(weights["linear"], 3)
    np.testing.assert_array_equal(expected_weights, linear_weights)


def test_ordinal(weights):
    expected_weights = np.array([[1, 0.667, 0], [0.667, 1, 0.667], [0, 0.667, 1]])
    ordinal_weights = np.round(weights["ordinal"], 3)
    np.testing.assert_array_equal(expected_weights, ordinal_weights)


def test_quadratic(weights):
    expected_weights = np.array([[1, 0.75, 0], [0.75, 1, 0.75], [0, 0.75, 1]])
    quadratic_weights = np.round(weights["quadratic"], 3)
    np.testing.assert_array_equal(expected_weights, quadratic_weights)


def test_radical(weights):
    expected_weights = np.array(
        [[1.0, 0.293, 0.0], [0.293, 1.0, 0.293], [0.0, 0.293, 1.0]]
    )
    radical_weights = np.round(weights["radical"], 3)
    np.testing.assert_array_equal(expected_weights, radical_weights)


def test_ratio(weights):
    expected_weights = np.array(
        [[1.0, 0.556, 0.0], [0.556, 1.0, 0.84], [0.0, 0.84, 1.0]]
    )
    ratio_weights = np.round(weights["ratio"], 3)
    np.testing.assert_array_equal(expected_weights, ratio_weights)


def test_ratio_exception(weights):
    w = Weights([0, 1, 2])
    with pytest.raises(ValueError):
        _ = w["ratio"]
