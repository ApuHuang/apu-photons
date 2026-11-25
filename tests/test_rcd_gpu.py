"""0.5：Bayer 解馬賽克改成 RCD＋星點白平衡，以及顯示卡記憶體不足時分段減半重試。"""

from itertools import product

import numpy as np
import pytest
import scipy.ndimage as ndi
from astropy.io import fits

from apu_photons import backend, calibration, debayer, drizzle, integrate
from apu_photons.combine import clip_combine
from apu_photons.engine import Settings, run

from .test_drizzle import _dithered
from .test_pipeline import _make

PATTERNS = ("RGGB", "BGGR", "GRBG", "GBRG")
HAS_GPU = backend.select("auto").gpu


def _mosaic(rgb: np.ndarray, pattern: str) -> np.ndarray:
    out = np.zeros(rgb.shape[1:], np.float32)
    for i, c in enumerate(pattern):
        dy, dx = i // 2, i % 2
        out[dy::2, dx::2] = rgb["RGB".index(c), dy::2, dx::2]
    return out


def _stars(h=256, w=256, n=150, seed=0) -> np.ndarray:
    """欠取樣的彩色星點（σ 0.9～1.6 px）＋平坦背景。"""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.full((3, h, w), 0.02, np.float32)
    for _ in range(n):
        cy, cx = rng.uniform(5, h - 5, 2)
        s, a = rng.uniform(0.9, 1.6), rng.uniform(0.05, 1.0)
        img += (rng.uniform(0.5, 1.5, 3)[:, None, None] * a *
                np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s * s))).astype(np.float32)
    return img


ADU = 10000.0   # 測試資料的尺度（RCD 的 EPS 是給 16-bit 滿刻度的，資料要是 ADU 的大小）


@pytest.mark.parametrize("pattern", PATTERNS)
def test_flat_field_and_original_samples_kept(pattern):
    rgb = np.empty((3, 32, 40), np.float32)
    rgb[0], rgb[1], rgb[2] = 3000, 5000, 2000
    out = debayer.rcd(_mosaic(rgb, pattern), pattern)
    np.testing.assert_allclose(out, rgb, rtol=1e-5)          # 每色版均勻 → 完全還原
    cfa = _mosaic(_stars(64, 64) * ADU, pattern)
    for out in (debayer.rcd(cfa, pattern), debayer.bayer_wb(cfa, pattern, (2.0, 0.6))):
        for i, c in enumerate(pattern):
            dy, dx = i // 2, i % 2
            np.testing.assert_allclose(out["RGB".index(c), dy::2, dx::2], cfa[dy::2, dx::2], rtol=1e-6)


@pytest.mark.parametrize("pattern", PATTERNS)
def test_sharper_and_more_accurate_than_bilinear(pattern):
    truth = _stars() * ADU
    cfa = _mosaic(truth, pattern)
    rc, bl = debayer.rcd(cfa, pattern), debayer.bilinear(cfa, pattern)
    err = lambda x: float(np.sqrt(((x - truth) ** 2).mean()))  # noqa: E731
    sharp = lambda x: float((ndi.gaussian_laplace(x.mean(axis=0), 1.0) ** 2).sum())  # noqa: E731
    assert err(rc) < 0.75 * err(bl)
    assert sharp(bl) / sharp(truth) < 0.7 and 0.85 < sharp(rc) / sharp(truth) < 1.15


def _colour_stars(h=256, w=256, n=120, colour=(0.25, 1.0, 1.75), seed=0):
    """同一個顏色的星點（顏色像 IC434：flat 燈很藍、紅只有綠的 1/4）＋平坦背景，ADU 尺度。"""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    lum = np.zeros((h, w), np.float32)
    pos = []
    for _ in range(n):
        cy, cx = rng.uniform(12, h - 12, 2)
        s, a = rng.uniform(1.0, 1.4), rng.uniform(0.3, 1.0)
        lum += (a * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s * s))).astype(np.float32)
        pos.append((cy, cx))
    img = np.stack([200 + 20000 * k * lum for k in colour]).astype(np.float32)
    return img, pos


def _aperture(img, pos, r=4):
    yy, xx = np.mgrid[0:img.shape[1], 0:img.shape[2]]
    out = []
    for cy, cx in pos:
        m = np.hypot(yy - cy, xx - cx) <= r
        out.append([(img[c][m] - 200).sum() for c in range(3)])
    return np.array(out)


@pytest.mark.parametrize("pattern", PATTERNS)
def test_white_balance_keeps_star_colour(pattern):
    """沒平衡的原始色彩（紅只有綠的 1/4）：不先白平衡的話色差內插會改星色；先乘白平衡、之後除回去就保持原色。"""
    truth, pos = _colour_stars()
    cfa = _mosaic(truth, pattern)
    want = _aperture(truth, pos)
    plain = _aperture(debayer.rcd(cfa, pattern), pos) / want
    wb = _aperture(debayer.bayer_wb(cfa, pattern, (4.0, 1 / 1.75)), pos) / want
    assert abs(np.median(wb[:, 0]) - 1) < 0.03 and abs(np.median(wb[:, 2]) - 1) < 0.03
    assert abs(np.median(plain[:, 0]) - 1) > 2 * abs(np.median(wb[:, 0]) - 1)


@pytest.mark.parametrize("pattern", PATTERNS)
def test_star_white_balance_measures_star_colour(pattern):
    truth, _pos = _colour_stars(512, 512, n=400, seed=1)
    rng = np.random.default_rng(2)
    cfa = _mosaic(truth + rng.normal(0, 5, truth.shape).astype(np.float32), pattern)
    r, b = debayer.star_white_balance(cfa, pattern)
    assert r == pytest.approx(4.0, rel=0.05) and b == pytest.approx(1 / 1.75, rel=0.05)
    assert debayer.star_white_balance(np.full((256, 256), 100, np.float32), pattern) is None  # 沒有星


def test_band_seams():
    """整合時分段解馬賽克：段落內部（離邊 ≥ RCD_RADIUS）跟整張一起做一樣，所以段落邊界不會有接縫。
    integrate.read_patch 會多讀 debayer.margin（Bayer＝RCD_RADIUS）。"""
    cfa = _mosaic(_stars(120, 80, seed=5) * ADU, "RGGB")
    k = debayer.RCD_RADIUS
    assert debayer.margin("RGGB") == k and debayer.margin(None) == 0
    whole = debayer.bayer_wb(cfa, "RGGB", (1.8, 0.7))
    part = debayer.bayer_wb(cfa[20:100], "RGGB", (1.8, 0.7))      # 起點是偶數列（對齊排列）
    np.testing.assert_array_equal(part[:, k:-k], whole[:, 20 + k:100 - k])


def test_xtrans_unchanged():
    """X-Trans 仍用色差內插（RCD 只用在 Bayer）。"""
    from apu_photons import cfa as cfamod
    pat = "GGRGGBGGBGGRBRGRBGGGBGGRGGRGGBRBGBRG"
    assert cfamod.is_xtrans(pat) and debayer.margin(pat) == 0
    data = np.random.default_rng(1).uniform(0, 1, (36, 36)).astype(np.float32)
    np.testing.assert_array_equal(debayer.demosaic(data, pat), debayer.xtrans_colordiff(data, pat))


@pytest.mark.skipif(not HAS_GPU, reason="沒有 NVIDIA GPU / CuPy")
@pytest.mark.parametrize("pattern", PATTERNS)
def test_gpu_matches_cpu(pattern):
    be = backend.select("gpu")
    cfa = _mosaic(_stars(seed=7) * ADU, pattern)
    cpu = debayer.bayer_wb(cfa, pattern, (1.9, 0.8))
    gpu = be.to_numpy(debayer.bayer_wb(be.xp.asarray(cfa), pattern, (1.9, 0.8), be.xp, be.ndi))
    np.testing.assert_allclose(gpu, cpu, rtol=1e-5, atol=1e-3)


# ---------------------------------------------------------------------- 顯示卡記憶體不足


class OutOfMemoryError(Exception):
    """模擬 CuPy 的記憶體不足（名稱一樣，backend.is_oom 認得）。"""


class FakeGPU:
    """用 numpy 假裝 GPU（測試分段減半重試；CI 沒有顯示卡）。"""
    name, gpu, device = "cuda", True, "fake"
    xp, ndi = np, ndi
    is_oom = staticmethod(backend.Backend.is_oom)
    fit_rows = backend.Backend.fit_rows

    def asarray(self, a, dtype=None):
        return np.asarray(a, dtype=dtype)

    def to_numpy(self, a):
        return np.asarray(a)

    def free(self):
        pass

    def memory_bytes(self):
        return 24 * 2 ** 30


def test_is_oom():
    assert backend.Backend.is_oom(OutOfMemoryError("x"))
    assert backend.Backend.is_oom(RuntimeError("CUDA_ERROR_OUT_OF_MEMORY: out of memory"))
    assert not backend.Backend.is_oom(ValueError("shape mismatch"))


def test_master_d810_size_retries_on_oom(monkeypatch, tmp_path):
    """D810（7380 px 寬）× 26 張 dark：分段估得太大、顯示卡記憶體不足時，這一段減半重試，結果跟用那個大小直接算一樣。"""
    rng = np.random.default_rng(0)
    n, h, w = 26, 40, 7380
    tmp = rng.normal(100, 5, (n, h, w)).astype(np.float32)
    tmp[3, 10, 100] = 5000                                  # 宇宙線：要被剔除
    sizes = []
    real = calibration.clip_combine

    def limited(stack, *a, **k):
        sizes.append(stack.shape[1])
        if stack.shape[1] > 10:
            raise OutOfMemoryError("Out of memory allocating 6,123,456,789 bytes")
        return real(stack, *a, **k)

    monkeypatch.setattr(calibration, "clip_combine", limited)
    out = calibration._combine_memmap(tmp, tmp_path / "x.npy", FakeGPU(), 1, 2048, None)
    assert sizes == [40, 20, 10, 10, 10, 10]               # 第一次整段（照舊估），失敗就減半，直到放得下
    want = np.concatenate([real(tmp[:, r:r + 10], low=3.0, high=3.0)[0] for r in range(0, h, 10)])
    np.testing.assert_array_equal(out, want)
    assert abs(out[10, 100] - 100) < 5


def test_master_without_oom_unchanged(tmp_path):
    """沒有記憶體不足時分段跟以前一樣（整段），結果跟直接整段算逐位元相同。"""
    tmp = np.random.default_rng(1).normal(100, 5, (12, 30, 200)).astype(np.float32)
    out = calibration._combine_memmap(tmp, tmp_path / "x.npy", FakeGPU(), 1, 2048, None)
    np.testing.assert_array_equal(out, clip_combine(tmp, low=3.0, high=3.0)[0])


def _bayer_inputs(tmp_path):
    _light, inputs = _make(tmp_path, bayer="RGGB", shifts=_dithered(10))
    return inputs


def test_integrate_and_drizzle_split_on_oom(monkeypatch, tmp_path):
    """整合、drizzle 在顯示卡記憶體不足時把那一段拆成兩半重算（log 會註明），結果跟沒拆的幾乎一樣。"""
    inputs = _bayer_inputs(tmp_path)
    monkeypatch.setattr(backend, "select", lambda mode="auto": FakeGPU())
    import apu_photons.engine as engine
    monkeypatch.setattr(engine.backend, "select", lambda mode="auto": FakeGPU())
    s = dict(crop_common=False, target="m", workers=1, drizzle=2, memory_mb=64)
    a = run(inputs, tmp_path / "plain", Settings(**s), echo=None)
    real_combine, real_strip = integrate.combine_band, drizzle.drizzle_strip

    def combine(be, stack, weights, spec):
        if stack.shape[2] > 24:
            raise OutOfMemoryError("Out of memory")
        return real_combine(be, stack, weights, spec)

    def strip(be, jobs, cals, rmaps, spec, q0, q1):
        if q1 - q0 > 40:
            raise OutOfMemoryError("Out of memory")
        return real_strip(be, jobs, cals, rmaps, spec, q0, q1)

    monkeypatch.setattr(integrate, "combine_band", combine)
    monkeypatch.setattr(drizzle, "drizzle_strip", strip)
    lines = []
    b = run(inputs, tmp_path / "split", Settings(**s), echo=lambda m: lines.append(str(m)))
    assert any("拆成兩半" in x or "splitting" in x for x in lines)
    for name in ("m_stack.fits", "m.fits"):
        x = fits.getdata(tmp_path / "plain" / name).astype(float)
        y = fits.getdata(tmp_path / "split" / name).astype(float)
        diff = np.abs(x - y)
        assert np.percentile(diff, 99.9) < 0.05 and (diff > 0.5).mean() < 1e-3
    assert a.output.name == b.output.name


@pytest.mark.parametrize("pattern", PATTERNS)
def test_demosaic_dispatch_uses_rcd_with_wb(pattern):
    cfa = _mosaic(_stars(48, 48, seed=2) * ADU, pattern)
    np.testing.assert_array_equal(debayer.demosaic(cfa, pattern, wb=(2.0, 0.5)), debayer.bayer_wb(cfa, pattern, (2.0, 0.5)))
    np.testing.assert_array_equal(debayer.demosaic(cfa, pattern), debayer.rcd(cfa, pattern))


def test_patterns_cover_all_phases():
    assert sorted(PATTERNS) == sorted("".join(p) for p in {("RG" + "GB"), ("BG" + "GR"), ("GR" + "BG"),
                                                             ("GB" + "RG")})
    assert len(list(product(PATTERNS, repeat=1))) == 4


def test_gpu_path_releases_cache_files(monkeypatch, tmp_path):
    """GPU 路徑（整合＋drizzle）結束後校正檔的 memmap 要馬上關：Windows 上開著的檔案刪不掉，清除快取會失敗
    （2026-11-22：分段重試的函式遞迴參照自己，閉包循環讓 memmap 等到垃圾回收才關）。"""
    import gc

    from apu_photons.cache import clear_cache, default_cache
    inputs = _bayer_inputs(tmp_path)
    import apu_photons.engine as engine
    monkeypatch.setattr(engine.backend, "select", lambda mode="auto": FakeGPU())
    gc.disable()
    try:
        run(inputs, tmp_path / "out", Settings(crop_common=False, target="m", workers=1, drizzle=2, memory_mb=64),
            echo=None)
        cache = default_cache(tmp_path / "out")
        assert cache.exists()
        clear_cache(cache)
        assert not cache.exists()
    finally:
        gc.enable()


@pytest.mark.skipif(not HAS_GPU, reason="沒有 NVIDIA GPU / CuPy")
def test_real_gpu_memory_released_before_retry(monkeypatch, tmp_path):
    """真的 GPU：失敗那次占滿顯示卡再丟記憶體不足，重試時要拿得回記憶體
    （2026-11-22：在 except 裡 free 放不掉——traceback 還拿著那些陣列——之後每次重試都不足）。"""
    be = backend.select("gpu")
    real = calibration.clip_combine
    calls = []

    def hog_then_fail(stack, *a, **k):
        calls.append(stack.shape[1])
        if len(calls) == 1:
            free, _total = be.xp.cuda.runtime.memGetInfo()
            big = be.xp.empty(int(free * 0.9) // 4, be.xp.float32)  # noqa: F841  （例外的 traceback 會拿著它）
            raise OutOfMemoryError("Out of memory allocating ...")
        return real(stack, *a, **k)

    monkeypatch.setattr(calibration, "clip_combine", hog_then_fail)
    tmp = np.random.default_rng(2).normal(100, 5, (12, 64, 512)).astype(np.float32)
    out = calibration._combine_memmap(tmp, tmp_path / "x.npy", be, 1, 2048, None)
    assert calls[0] == 64 and calls[1] == 32 and out.shape == (64, 512)


class SmallGPU(FakeGPU):
    def __init__(self, free):
        self._free = free

    def memory_bytes(self):
        return self._free


def test_fit_rows_keeps_band_when_it_fits():
    """照舊估的分段放得下就不動（結果跟以前逐位元相同），放不下才縮到放得下。"""
    from apu_photons.combine import GPU_PEAK_BYTES
    n, w = 26, 7380                                             # D810 × 26 張
    per_row = n * w * GPU_PEAK_BYTES
    assert SmallGPU(24 * 2 ** 30).fit_rows(500, per_row) == 500
    rows = SmallGPU(22 * 2 ** 30).fit_rows(2797, per_row)       # 以前估的 2797 列要約 25 GB
    assert rows < 2797 and rows * per_row <= 22 * 2 ** 30 * backend.GPU_FILL
    assert SmallGPU(10 * 2 ** 20).fit_rows(2797, per_row) == 8  # 再小也至少 8 列


def test_master_band_shrinks_when_estimate_exceeds_gpu(monkeypatch, tmp_path):
    sizes = []
    real = calibration.clip_combine

    def spy(stack, *a, **k):
        sizes.append(stack.shape[1])
        return real(stack, *a, **k)

    monkeypatch.setattr(calibration, "clip_combine", spy)
    tmp = np.random.default_rng(3).normal(100, 5, (26, 64, 7380)).astype(np.float32)
    calibration._combine_memmap(tmp, tmp_path / "x.npy", SmallGPU(26 * 7380 * 52 * 20 / 0.8), 1, 2048, None)
    assert max(sizes) <= 20 and sum(sizes) == 64
