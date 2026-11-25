"""0.5：校正的兩個修正——master dark 熱像素的 σ（量化的 DSLR dark）。dark 配對張數見 test_groups。"""

import numpy as np

from apu_photons import calibration


def _hot(n_frames, rng, shape=(400, 400), n_hot=200):
    """整數 RAW 的 dark（讀出雜訊 0.7 ADU，DSLR 低 ISO）n 張取中位數；放 n_hot 個真的熱像素（+40 ADU）。"""
    frames = np.round(rng.normal(512, 0.7, (n_frames,) + shape)).astype(np.float32)
    dark = np.median(frames, axis=0).astype(np.float32)
    ys, xs = rng.integers(10, shape[0] - 10, n_hot), rng.integers(10, shape[1] - 10, n_hot)
    dark[ys, xs] += 40
    truth = np.zeros(shape, bool)
    truth[ys, xs] = True
    return dark, truth


def test_quantized_master_dark_does_not_flag_everything():
    """3、4、11、19 張整數 dark 的中位數：殘差大多是 0，MAD＝0 → 以前把 0.5～22% 的像素標成熱像素
    （RedCat 實拍 12.5%）；現在只標真的熱像素。"""
    rng = np.random.default_rng(0)
    for n in (3, 4, 11, 19):
        dark, truth = _hot(n, rng)
        bad = calibration.hot_from_dark(dark, "RGGB")
        assert bad.sum() <= truth.sum() + 5, (n, int(bad.sum()))
        assert bad[truth].mean() > 0.95, n


def test_gaussian_dark_unchanged():
    """一般（不量化）的 dark：σ 跟以前的 MAD 一樣，結果不變。"""
    rng = np.random.default_rng(1)
    dark = rng.normal(100, 3, (300, 300)).astype(np.float32)
    dark[50, 60] += 100
    resid = dark - 100
    assert calibration._dark_sigma(resid) == calibration._mad_sigma(resid)
    bad = calibration.hot_from_dark(dark, None)
    assert bad[50, 60] and bad.sum() < 10
