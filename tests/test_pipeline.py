import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from astroclean import calibrate, remove_trail, flatten_glow, astroclean

N = 240
rng = np.random.default_rng(0)
y, x = np.mgrid[:N, :N].astype(float)

def sky():
    img = 0.15 + rng.normal(0, 0.01, (N, N))
    for _ in range(25):
        sx, sy = rng.integers(10, N - 10, 2)
        img += 0.6 * np.exp(-((x - sx) ** 2 + (y - sy) ** 2) / 4)
    return img

def add_trail(img):
    d = np.abs((x - 20) * np.sin(np.radians(24)) - (y - 30) * np.cos(np.radians(24)))
    return img + 0.3 * np.exp(-d ** 2 / (2 * 1.6 ** 2))

def test_calibrate_flattens_vignette():
    flat = 1 - 0.3 * (((x - N / 2) ** 2 + (y - N / 2) ** 2) / (N / 2) ** 2 / 2)
    dark = np.full((N, N), 0.02)
    light = dark + 0.5 * flat
    out = calibrate(light, dark, dark + 0.8 * flat)
    assert out.std() < 0.01

def test_trail_is_found_and_filled():
    img = add_trail(sky())
    out, mask, _ = remove_trail(img)
    assert mask.sum() > 200
    assert out[mask].mean() < img[mask].mean() - 0.1

def test_glow_is_flattened():
    img = sky() + 0.3 * (y / N)
    out, bg = flatten_glow(img)
    assert np.median(out[:60]) - np.median(out[-60:]) < 0.02

def test_pipeline_adds_no_new_stars():
    img = add_trail(sky() + 0.2 * (y / N))
    dark = np.zeros((N, N)); flat = np.ones((N, N)) * 0.9
    r = astroclean(img, dark, flat)
    assert r['trust']['new_stars'] == 0
    assert r['trust']['star_flux_kept'] > 0.95
