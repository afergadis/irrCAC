import numpy as np
import pytest

from irrCAC.datasets import (
    raw_4raters,
    raw_5observers,
    raw_ben_gerry,
    raw_g1g2,
    raw_gender,
)
from irrCAC.raw import CAC

expected = {
    "raw_4raters_identity": {
        "coefficient_value": 0.773,
        "coefficient_name": "Brennan-Prediger",
        "confidence_interval": (0.454, 1),
        "p_value": 0.00011878043481217126,
        "z": 5.34,
        "se": 0.145,
        "pa": 0.818,
        "pe": 0.2,
    },
    "raw_4raters_bipolar": {
        "coefficient_value": 0.888,
        "coefficient_name": "Brennan-Prediger",
        "confidence_interval": (0.641, 1),
        "p_value": 3.6903225878459622e-06,
        "z": 7.898,
        "se": 0.112,
        "pa": 0.968,
        "pe": 0.717,
    },
    "raw_4raters_circular": {
        "coefficient_value": 0.824,
        "coefficient_name": "Brennan-Prediger",
        "confidence_interval": (0.522, 1),
        "p_value": 4.3790639910223916e-05,
        "z": 6.013,
        "se": 0.137,
        "pa": 0.902,
        "pe": 0.447,
    },
    "raw_4raters_linear": {
        "coefficient_value": 0.848,
        "coefficient_name": "Brennan-Prediger",
        "confidence_interval": (0.577, 1),
        "p_value": 1.3312785866137489e-05,
        "z": 6.878,
        "se": 0.123,
        "pa": 0.939,
        "pe": 0.6,
    },
    "raw_4raters_ordinal": {
        "coefficient_value": 0.886,
        "coefficient_name": "Brennan-Prediger",
        "confidence_interval": (0.636, 1),
        "p_value": 4.2455166041621695e-06,
        "z": 7.782,
        "se": 0.114,
        "pa": 0.968,
        "pe": 0.72,
    },
    "raw_4raters_quadratic": {
        "coefficient_value": 0.902,
        "coefficient_name": "Brennan-Prediger",
        "confidence_interval": (0.657, 1),
        "p_value": 2.8027398626395694e-06,
        "z": 8.129,
        "se": 0.111,
        "pa": 0.975,
        "pe": 0.75,
    },
    "raw_4raters_radical": {
        "coefficient_value": 0.813,
        "coefficient_name": "Brennan-Prediger",
        "confidence_interval": (0.52, 1),
        "p_value": 3.759569195294077e-05,
        "z": 6.12,
        "se": 0.133,
        "pa": 0.897,
        "pe": 0.452,
    },
    "raw_4raters_ratio": {
        "coefficient_value": 0.84,
        "coefficient_name": "Brennan-Prediger",
        "confidence_interval": (0.549, 1),
        "p_value": 2.7022355989170244e-05,
        "z": 6.355,
        "se": 0.132,
        "pa": 0.954,
        "pe": 0.713,
    },
    "raw_4raters_custom": {
        "coefficient_value": 0.773,
        "coefficient_name": "Brennan-Prediger",
        "confidence_interval": (0.454, 1),
        "p_value": 0.00011878043481217126,
        "z": 5.34,
        "se": 0.145,
        "pa": 0.886,
        "pe": 0.5,
    },
    "raw_5observers_identity": {
        "coefficient_value": 0.487,
        "coefficient_name": "Brennan-Prediger",
        "confidence_interval": (0.228, 0.747),
        "p_value": 0.0006183013903303669,
        "z": 4.032,
        "se": 0.121,
        "pa": 0.616,
        "pe": 0.25,
    },
    "raw_g1g2_identity": {
        "coefficient_value": 0.679,
        "coefficient_name": "Brennan-Prediger",
        "confidence_interval": (0.385, 0.974),
        "p_value": 0.0001241869184069877,
        "z": 4.988,
        "se": 0.136,
        "pa": 0.744,
        "pe": 0.2,
    },
    "raw_gender_identity": {
        "coefficient_value": 0.183,
        "coefficient_name": "Brennan-Prediger",
        "confidence_interval": (-0.035, 0.402),
        "p_value": 0.046884427846722976,
        "z": 1.798,
        "se": 0.102,
        "pa": 0.456,
        "pe": 0.333,
    },
    "raw_ben_gerry_identity": {
        "coefficient_value": 0.659,
        "coefficient_name": "Brennan-Prediger",
        "confidence_interval": (0.251, 1),
        "p_value": 0.0022465606658805815,
        "z": 3.557,
        "se": 0.185,
        "pa": 0.727,
        "pe": 0.2,
    },
}

custom_weights = np.array(
    [
        [1.00, 0.75, 0.50, 0.25, 0.00],
        [0.00, 1.00, 0.75, 0.50, 0.25],
        [0.25, 0.00, 1.00, 0.75, 0.50],
        [0.50, 0.25, 0.00, 1.00, 0.75],
        [0.75, 0.50, 0.25, 0.00, 1.00],
    ]
)

test_ids = [f"{key:25s}" for key in expected.keys()]


@pytest.mark.parametrize(
    "data, weights, expected",
    [
        (raw_4raters(), "identity", expected["raw_4raters_identity"]),
        (raw_4raters(), "bipolar", expected["raw_4raters_bipolar"]),
        (raw_4raters(), "circular", expected["raw_4raters_circular"]),
        (raw_4raters(), "linear", expected["raw_4raters_linear"]),
        (raw_4raters(), "ordinal", expected["raw_4raters_ordinal"]),
        (raw_4raters(), "quadratic", expected["raw_4raters_quadratic"]),
        (raw_4raters(), "radical", expected["raw_4raters_radical"]),
        (raw_4raters(), "ratio", expected["raw_4raters_ratio"]),
        (raw_4raters(), custom_weights, expected["raw_4raters_custom"]),
        (raw_5observers(), "identity", expected["raw_5observers_identity"]),
        (raw_g1g2(), "identity", expected["raw_g1g2_identity"]),
        (raw_gender(), "identity", expected["raw_gender_identity"]),
        (raw_ben_gerry(), "identity", expected["raw_ben_gerry_identity"]),
    ],
    ids=test_ids,
)
def test_bp(data, weights, expected):
    cac = CAC(data, weights=weights, digits=3)
    est = cac.bp()["est"]
    est_without_p_value = {key: value for key, value in est.items() if key != "p_value"}
    expected_without_p_value = {
        key: value for key, value in expected.items() if key != "p_value"
    }
    assert est_without_p_value == expected_without_p_value
    assert est["p_value"] == pytest.approx(expected["p_value"])


def test_bp_missing_ratings_are_not_categories():
    cac = CAC(raw_4raters())
    assert cac.categories == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert cac.bp()["est"]["coefficient_value"] == 0.77273
