# Test suite for the RBM training, sampling, persistence and validation logic.
import os

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for headless testing

import numpy as np
import pytest

from restricted_boltzmann.main import RestrictedBoltzmann


@pytest.fixture(scope="module")
def binary_data():
    """Small synthetic binary dataset (80 samples, 16 features)."""
    rng = np.random.default_rng(42)
    return rng.integers(0, 2, size=(80, 16)).astype(np.float32)


@pytest.fixture()
def trained_rbm(binary_data):
    """A model trained briefly on the synthetic data."""
    rbm = RestrictedBoltzmann()
    rbm.train(
        binary_data,
        hidden_units=8,
        visible_units=16,
        epochs=2,
        batch_size=32,
        plot=False,
        random_state=0,
        seed=0,
    )
    return rbm


def test_train_initializes_parameters(trained_rbm):
    """Training initializes W, vb and hb with the right shapes."""
    assert trained_rbm.W is not None
    assert trained_rbm.W.shape == (16, 8)
    assert trained_rbm.vb.shape == (16,)
    assert trained_rbm.hb.shape == (8,)


def test_predict_proba_shape_and_range(trained_rbm, binary_data):
    """predict_proba returns well-formed probabilities."""
    proba = trained_rbm.predict_proba(binary_data)
    assert proba.shape == (80, 16)
    assert np.all((proba >= 0.0) & (proba <= 1.0))


def test_transform_matches_get_hidden_activations(trained_rbm, binary_data):
    """transform() is an alias of get_hidden_activations()."""
    assert np.allclose(
        trained_rbm.transform(binary_data), trained_rbm.get_hidden_activations(binary_data)
    )


def test_sample_returns_binary_samples(trained_rbm):
    """Gibbs sampling returns the requested number of binary samples."""
    samples = trained_rbm.sample(n_samples=5, n_steps=3, seed=7)
    assert samples.shape == (5, 16)
    assert np.isin(samples, [0.0, 1.0]).all()


def test_sample_is_reproducible_with_seed(trained_rbm):
    """Sampling with the same seed produces identical output."""
    s1 = trained_rbm.sample(n_samples=3, n_steps=3, seed=11)
    s2 = trained_rbm.sample(n_samples=3, n_steps=3, seed=11)
    assert np.array_equal(s1, s2)


def test_save_load_roundtrip(trained_rbm, tmp_path):
    """save_model + load_model restore identical weights without manual dims.

    Uses pytest's tmp_path, which on Windows may contain non-ASCII
    characters (usernames) — this exercises the ASCII-safe path conversion.
    """
    checkpoint_dir = tmp_path / "ckpt"
    trained_rbm.save_model(str(checkpoint_dir))

    loaded = RestrictedBoltzmann()
    loaded.load_model(str(checkpoint_dir))

    assert loaded.hidden_units == 8
    assert loaded.visible_units == 16
    assert np.array_equal(loaded.W.numpy(), trained_rbm.W.numpy())
    assert np.array_equal(loaded.vb.numpy(), trained_rbm.vb.numpy())
    assert np.array_equal(loaded.hb.numpy(), trained_rbm.hb.numpy())


def test_save_load_relative_path_non_ascii_cwd(trained_rbm, tmp_path, monkeypatch):
    """Regression: relative checkpoint paths under a non-ASCII cwd.

    GetShortPathNameW returns broken relative results for relative
    inputs, so the conversion must resolve to an absolute path first.
    """
    import shutil

    monkeypatch.chdir(tmp_path)
    checkpoint_dir = os.path.join("model", "ml-rbm-genetic")
    trained_rbm.save_model(checkpoint_dir)

    loaded = RestrictedBoltzmann()
    loaded.load_model(checkpoint_dir)
    assert np.array_equal(loaded.W.numpy(), trained_rbm.W.numpy())
    shutil.rmtree(os.path.join(str(tmp_path), "model"), ignore_errors=True)


def test_sample_requires_trained_model():
    """sample() raises RuntimeError on an uninitialized model."""
    with pytest.raises(RuntimeError):
        RestrictedBoltzmann().sample()


def test_save_requires_trained_model(tmp_path):
    """save_model() raises RuntimeError on an uninitialized model."""
    with pytest.raises(RuntimeError):
        RestrictedBoltzmann().save_model(str(tmp_path))


def test_load_model_without_metadata_raises(tmp_path):
    """load_model() fails with a clear error when dims are unknown."""
    empty_dir = tmp_path / "empty_ckpt"
    empty_dir.mkdir()
    with pytest.raises(ValueError):
        RestrictedBoltzmann().load_model(str(empty_dir))


def test_train_validation_errors(binary_data):
    """Input validation rejects bad hyperparameters and dimensions."""
    rbm = RestrictedBoltzmann()
    with pytest.raises(ValueError):
        rbm.train(binary_data, hidden_units=0, visible_units=16)
    with pytest.raises(ValueError):
        rbm.train(binary_data, hidden_units=4, visible_units=32)
    with pytest.raises(ValueError):
        rbm.train(np.zeros((10, 0)), hidden_units=4, visible_units=0)


def test_train_is_reproducible(binary_data):
    """Training with the same seed produces identical weights."""
    rbm1 = RestrictedBoltzmann()
    rbm1.train(binary_data, hidden_units=4, visible_units=16, epochs=1, plot=False, seed=0)
    rbm2 = RestrictedBoltzmann()
    rbm2.train(binary_data, hidden_units=4, visible_units=16, epochs=1, plot=False, seed=0)
    assert np.allclose(rbm1.W.numpy(), rbm2.W.numpy())


def test_train_genetic():
    """Genetic training assigns valid parameters to the model."""
    rng = np.random.default_rng(1)
    data = rng.integers(0, 2, size=(40, 16)).astype(np.float32)
    rbm = RestrictedBoltzmann()
    rbm.train_genetic(
        data,
        hidden_units=4,
        visible_units=16,
        population_size=4,
        generations=2,
        plot=False,
        random_state=0,
        seed=0,
    )
    assert rbm.W.shape == (16, 4)
    assert rbm.hb.shape == (4,)


def test_train_genetic_validation():
    """Genetic training validates population and elite sizes."""
    rbm = RestrictedBoltzmann()
    with pytest.raises(ValueError):
        rbm.train_genetic(np.zeros((10, 16)), hidden_units=4, visible_units=16, population_size=1)
    with pytest.raises(ValueError):
        rbm.train_genetic(
            np.zeros((10, 16)),
            hidden_units=4,
            visible_units=16,
            population_size=2,
            elite_size=5,
        )


def test_train_genetic_warm_start_requires_initialized_model():
    """warm_start=True fails when the model is uninitialized."""
    with pytest.raises(ValueError):
        RestrictedBoltzmann().train_genetic(
            np.zeros((10, 16)), hidden_units=4, visible_units=16, warm_start=True
        )
