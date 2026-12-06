import pytest

from irrCAC.benchmark import Benchmark


@pytest.fixture(scope="session")
def benchmark():
    return Benchmark(coeff=0.67, se=0.15)


def test_altman(benchmark):
    expected_cumprob = [0.18168, 0.67511, 0.96356, 0.99912, 1.0]
    result = benchmark.altman()
    cumprob = result["CumProb"]
    assert expected_cumprob == cumprob


def test_cicchetti_sparrow(benchmark):
    expected_cumprob = [0.28699, 0.67511, 0.96356, 1.0]
    result = benchmark.cicchetti_sparrow()
    cumprob = result["CumProb"]
    assert expected_cumprob == cumprob


def test_fleiss(benchmark):
    expected_cumprob = [0.28699, 0.96356, 1.0]
    result = benchmark.fleiss()
    cumprob = result["CumProb"]
    assert expected_cumprob == cumprob


def test_landis_koch(benchmark):
    expected_cumprob = [0.18168, 0.67511, 0.96356, 0.99912, 1.0, 1.0]
    result = benchmark.landis_koch()
    cumprob = result["CumProb"]
    assert expected_cumprob == cumprob


def test_regier(benchmark):
    expected_cumprob = [0.18168, 0.67511, 0.96356, 0.99912, 1.0]
    result = benchmark.regier()
    cumprob = result["CumProb"]
    assert expected_cumprob == cumprob


def test_custom_scale(benchmark):
    my_scale = dict(
        lb=[0.0, 0.3, 0.6],
        ub=[0.3, 0.6, 1.0],
        interp=["Poor", "Acceptable", "Excellent"],
        scale_name="My Scale",
    )
    expected_cumprob = [0.00691, 0.32488, 1.0]
    result = benchmark.interpret(my_scale)
    cumprob = result["CumProb"]
    assert expected_cumprob == cumprob


def test_interpretation_raises_valueerror(benchmark):
    error_scale = dict()
    with pytest.raises(ValueError):
        _ = benchmark.interpret(error_scale)
