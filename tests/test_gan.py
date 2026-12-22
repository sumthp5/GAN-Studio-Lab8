from pathlib import Path
from urllib.request import urlopen
import numpy as np
import onnxruntime as ort
import pytest

ROOT = Path(__file__).resolve().parents[1]

@pytest.fixture(scope='session')
def session():
    return ort.InferenceSession(str(ROOT / 'models/dcgan.onnx'), providers=['CPUExecutionProvider'])

def noise(seed, n=1, scale=1.0):
    return (np.random.default_rng(seed).standard_normal((n, 100))*scale).astype(np.float32)

def generate(session, z):
    return session.run(None, {session.get_inputs()[0].name: z})[0]

def test_model_load(session):
    assert session.get_providers()[0] == 'CPUExecutionProvider'

@pytest.mark.parametrize('n', [1, 8, 16, 64])
def test_output_shape(session, n):
    assert generate(session, noise(42, n)).shape == (n, 3, 32, 32)

def test_output_range(session):
    y = generate(session, noise(42, 16))
    assert np.isfinite(y).all()
    assert y.min() >= -1.00001 and y.max() <= 1.00001

def test_seed_reproducibility(session):
    np.testing.assert_allclose(generate(session, noise(42, 16)), generate(session, noise(42, 16)), atol=1e-6)

def test_different_seeds(session):
    assert not np.allclose(generate(session, noise(42)), generate(session, noise(123)))

def test_noise_scale(session):
    assert not np.allclose(generate(session, noise(42, scale=.5)), generate(session, noise(42, scale=1.5)))

def test_interpolation(session):
    a, b = noise(42), noise(123)
    t = np.linspace(0, 1, 8, dtype=np.float32)[:, None]
    z = (1-t)*a+t*b
    y = generate(session, z)
    assert y.shape == (8, 3, 32, 32)
    np.testing.assert_allclose(y[:1], generate(session, a), atol=1e-5)
    np.testing.assert_allclose(y[-1:], generate(session, b), atol=1e-5)

def test_web_health():
    with urlopen('http://localhost:8501/_stcore/health', timeout=10) as response:
        assert response.status == 200
        assert response.read().strip().lower() == b'ok'
