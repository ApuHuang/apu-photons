"""解馬賽克：Bayer 用 Hamilton–Adams（邊緣方向的綠＋色差內插，0.5），富士 X-Trans 用色差內插。
輸入的切片起點必須對齊排列的週期（Bayer 偶數列、偶數行；X-Trans 6 的倍數）。

可在 CPU（numpy + scipy.ndimage）或 GPU（cupy + cupyx.scipy.ndimage）上跑。
"""

from __future__ import annotations

import numpy as np
import scipy.ndimage as _ndi

from . import cfa

_K_RB = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 4.0
_K_G = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]], np.float32) / 4.0


def _sparse(cfa, pattern: str, color: str, xp):
    """只留這個顏色的像素、其他填 0。用跨步切片，不建整張的座標與遮罩
    （以前每次都在 CPU 上建，Seestar 這種幾百張小圖時占整合時間的大半）。"""
    out = xp.zeros(tuple(cfa.shape), xp.float32)
    for i, c in enumerate(pattern):
        if c == color:
            dy, dx = i // 2, i % 2
            out[dy::2, dx::2] = cfa[dy::2, dx::2]
    return out


def _color_masks(pattern: str, shape, xp) -> dict:
    out = {c: xp.zeros(tuple(shape), bool) for c in "RGB"}
    for i, c in enumerate(pattern):
        dy, dx = i // 2, i % 2
        out[c][dy::2, dx::2] = True
    return out


# ---------------------------------------------------------------- RCD（0.5 起 Bayer 的預設）
# Luis Sanz Rodríguez 的 Ratio Corrected Demosaicing v2.3（RawTherapee／darktable／librtprocess 用的版本），照公開的演算法寫：
# 方向判別用 7 點高通的平方、綠用低通比例修正的四方向估計、紅藍在對角／十字方向內插色差。
_RCD_EPS = 1e-5
# 原版在 0～1 的資料上跑（EPS 是給那個尺度的）：除以固定的 16-bit 滿刻度，不用這一段的最大值，
# 結果才不會因為分段方式（GPU／CPU、記憶體不足時拆段）而不同
_RCD_SCALE = 65535.0
# 輸出像素用到輸入 ±10 px 的範圍（綠 5、對角色差再 2、十字色差再 3）：整合分段讀檔時要多讀這麼多才不會有接縫
RCD_RADIUS = 10


class _Shift:
    """S(dy, dx)[y, x] = a[y + dy, x + dx]（邊緣反射）。"""

    def __init__(self, a, pad, xp):
        self.p = xp.pad(a, pad, mode="reflect")
        self.pad = pad
        self.h, self.w = a.shape

    def __call__(self, dy, dx):
        k = self.pad
        return self.p[k + dy:k + dy + self.h, k + dx:k + dx + self.w]


def _intp(a, b, c):
    return a * (b - c) + c


def rcd(cfa, pattern: str, xp=np, ndi=_ndi):
    """Bayer 的 RCD 解馬賽克：回傳 (3, H, W) 的 R, G, B；原本就是這個顏色的像素保持原值。

    原版假設資料 ≥ 0（低通的比例修正）；校正後的天文資料在天空附近有負值，所以低通值夾在 ≥ 0。
    要搭配白平衡用（`bayer_wb`）：色差內插假設各色大致平衡，沒平衡的原始資料（例如紅只有綠的 1/4）會改星色。"""
    cfa = xp.asarray(cfa, xp.float32)
    m = _color_masks(pattern, cfa.shape, xp)
    c = cfa / _RCD_SCALE
    P = 6
    S = _Shift(c, P, xp)
    a = xp.abs
    EPS = _RCD_EPS

    def hp(dy, dx):   # 7 點高通的平方，方向 (dy, dx)
        return (S(-3 * dy, -3 * dx) - 3 * S(-2 * dy, -2 * dx) - S(-dy, -dx) + 6 * S(0, 0)
                - S(dy, dx) - 3 * S(2 * dy, 2 * dx) + S(3 * dy, 3 * dx)) ** 2

    def sh(arr, dy, dx):
        return _Shift(arr, P, xp)(dy, dx)

    def disc(d):
        D = _Shift(d, P, xp)
        nb = 0.25 * (D(-1, -1) + D(-1, 1) + D(1, -1) + D(1, 1))
        return xp.where(a(0.5 - d) < a(0.5 - nb), nb, d)

    # 1. 水平／垂直判別
    bv, bh = hp(1, 0), hp(0, 1)
    v_stat = xp.maximum(EPS, sh(bv, -1, 0) + bv + sh(bv, 1, 0))
    h_stat = xp.maximum(EPS, sh(bh, 0, -1) + bh + sh(bh, 0, 1))
    vh_disc = disc(v_stat / (v_stat + h_stat))
    del bv, bh, v_stat, h_stat
    # 2. 低通（比例修正用）
    lpf = (S(0, 0) + 0.5 * (S(-1, 0) + S(1, 0) + S(0, -1) + S(0, 1))
           + 0.25 * (S(-1, -1) + S(-1, 1) + S(1, -1) + S(1, 1)))
    L = _Shift(xp.maximum(lpf, 0), P, xp)
    del lpf
    # 3. 綠
    n_grad = EPS + a(S(-1, 0) - S(1, 0)) + a(S(0, 0) - S(-2, 0)) + a(S(-1, 0) - S(-3, 0)) + a(S(-2, 0) - S(-4, 0))
    s_grad = EPS + a(S(-1, 0) - S(1, 0)) + a(S(0, 0) - S(2, 0)) + a(S(1, 0) - S(3, 0)) + a(S(2, 0) - S(4, 0))
    w_grad = EPS + a(S(0, -1) - S(0, 1)) + a(S(0, 0) - S(0, -2)) + a(S(0, -1) - S(0, -3)) + a(S(0, -2) - S(0, -4))
    e_grad = EPS + a(S(0, -1) - S(0, 1)) + a(S(0, 0) - S(0, 2)) + a(S(0, 1) - S(0, 3)) + a(S(0, 2) - S(0, 4))
    l0 = L(0, 0)
    n_est = S(-1, 0) * (1 + (l0 - L(-2, 0)) / (EPS + l0 + L(-2, 0)))
    s_est = S(1, 0) * (1 + (l0 - L(2, 0)) / (EPS + l0 + L(2, 0)))
    w_est = S(0, -1) * (1 + (l0 - L(0, -2)) / (EPS + l0 + L(0, -2)))
    e_est = S(0, 1) * (1 + (l0 - L(0, 2)) / (EPS + l0 + L(0, 2)))
    v_est = (s_grad * n_est + n_grad * s_est) / (n_grad + s_grad)
    h_est = (w_grad * e_est + e_grad * w_est) / (e_grad + w_grad)
    g = xp.where(m["G"], c, _intp(vh_disc, h_est, v_est))
    del n_grad, s_grad, w_grad, e_grad, n_est, s_est, w_est, e_est, v_est, h_est, l0, L
    rgb = xp.empty((3,) + tuple(c.shape), xp.float32)
    rgb[1] = g
    rgb[0] = xp.where(m["R"], c, 0)
    rgb[2] = xp.where(m["B"], c, 0)
    # 4.1–4.2 對角判別
    p_diff, q_diff = hp(1, 1), hp(1, -1)
    p_stat = xp.maximum(EPS, sh(p_diff, -1, -1) + p_diff + sh(p_diff, 1, 1))
    q_stat = xp.maximum(EPS, sh(q_diff, -1, 1) + q_diff + sh(q_diff, 1, -1))
    pq_disc = disc(p_stat / (p_stat + q_stat))
    del p_diff, q_diff, p_stat, q_stat
    G = _Shift(g, P, xp)
    # 4.3 R 位置的 B、B 位置的 R（對角方向的色差）
    for ci, cn in ((0, "R"), (2, "B")):
        oc = 2 - ci
        X = _Shift(rgb[oc], P, xp)
        nw_grad = EPS + a(X(-1, -1) - X(1, 1)) + a(X(-1, -1) - X(-3, -3)) + a(G(0, 0) - G(-2, -2))
        ne_grad = EPS + a(X(-1, 1) - X(1, -1)) + a(X(-1, 1) - X(-3, 3)) + a(G(0, 0) - G(-2, 2))
        sw_grad = EPS + a(X(-1, 1) - X(1, -1)) + a(X(1, -1) - X(3, -3)) + a(G(0, 0) - G(2, -2))
        se_grad = EPS + a(X(-1, -1) - X(1, 1)) + a(X(1, 1) - X(3, 3)) + a(G(0, 0) - G(2, 2))
        nw = X(-1, -1) - G(-1, -1)
        ne = X(-1, 1) - G(-1, 1)
        sw = X(1, -1) - G(1, -1)
        se = X(1, 1) - G(1, 1)
        p_est = (nw_grad * se + se_grad * nw) / (nw_grad + se_grad)
        q_est = (ne_grad * sw + sw_grad * ne) / (ne_grad + sw_grad)
        rgb[oc] = xp.where(m[cn], g + _intp(pq_disc, q_est, p_est), rgb[oc])
    # 4.4 綠位置的 R、B（十字方向的色差）
    for ci in (0, 2):
        X = _Shift(rgb[ci], P, xp)
        n_grad = EPS + a(G(0, 0) - G(-2, 0)) + a(X(-1, 0) - X(1, 0)) + a(X(-1, 0) - X(-3, 0))
        s_grad = EPS + a(G(0, 0) - G(2, 0)) + a(X(1, 0) - X(-1, 0)) + a(X(1, 0) - X(3, 0))
        w_grad = EPS + a(G(0, 0) - G(0, -2)) + a(X(0, -1) - X(0, 1)) + a(X(0, -1) - X(0, -3))
        e_grad = EPS + a(G(0, 0) - G(0, 2)) + a(X(0, 1) - X(0, -1)) + a(X(0, 1) - X(0, 3))
        n_est = X(-1, 0) - G(-1, 0)
        s_est = X(1, 0) - G(1, 0)
        w_est = X(0, -1) - G(0, -1)
        e_est = X(0, 1) - G(0, 1)
        v_est = (n_grad * s_est + s_grad * n_est) / (n_grad + s_grad)
        h_est = (e_grad * w_est + w_grad * e_est) / (e_grad + w_grad)
        rgb[ci] = xp.where(m["G"], g + _intp(vh_disc, h_est, v_est), rgb[ci])
    out = rgb * _RCD_SCALE
    for i, cn in enumerate("RGB"):
        out[i] = xp.where(m[cn], cfa, out[i])
    return out.astype(xp.float32)


def bayer_wb(data, pattern: str, wb: tuple[float, float] | None, xp=np, ndi=_ndi):
    """Bayer 解馬賽克（0.5 起）：先乘白平衡（wb＝紅、藍相對綠的增益）、RCD、再除回去，輸出仍是原始色彩。

    Photons 的 flat 各色自己正規化，校正後保留相機原本的色彩比例（DSLR 加上偏藍的 flat 燈時紅可能只有綠的 1/4）；
    色差內插在這種資料上會改星色（IC434 不加白平衡紅 ×1.85），先平衡就沒有這個問題
    （研究紀錄 Photons_research/RESULTS_2026-11-22.md）。wb 是 None 時直接 RCD。"""
    if not wb:
        return rcd(data, pattern, xp, ndi)
    g = np.array([wb[0], 1.0, wb[1]], np.float32)
    data = xp.asarray(data, xp.float32)
    gain = xp.empty(data.shape, xp.float32)
    for i, c in enumerate(pattern):
        gain[i // 2::2, i % 2::2] = float(g["RGB".index(c)])
    return rcd(data * gain, pattern, xp, ndi) / xp.asarray(g)[:, None, None]


def star_white_balance(data, pattern: str) -> tuple[float, float] | None:
    """Bayer 解馬賽克用的白平衡：讓這張星點的中位數顏色變中性，回傳 (G/R, G/B)；星不夠（< 20 顆）時 None。

    2×2 合併成半解析度的 R、G、B，找 30σ 以上、沒飽和的星（最多 3000 顆），半徑 1.5 的孔徑扣環形背景。
    只影響解馬賽克（乘上去之後會除回來），不改輸出的色彩。在校正後、CPU 上算（prepare 的工作行程）。"""
    a = np.asarray(data, np.float32)
    h, w = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
    planes: dict[str, list] = {"R": [], "G": [], "B": []}
    for i, c in enumerate(pattern):
        planes[c].append(a[i // 2:h:2, i % 2:w:2])
    R, G, B = planes["R"][0], (planes["G"][0] + planes["G"][1]) / 2, planes["B"][0]
    lum = R + G + B
    if min(lum.shape) < 40:
        return None
    bg = _ndi.median_filter(lum[::8, ::8], 9)
    bg = np.kron(bg, np.ones((8, 8), np.float32))[:lum.shape[0], :lum.shape[1]]
    hp = lum - bg
    sub = hp[::7, ::7]
    s = 1.4826 * float(np.median(np.abs(sub - np.median(sub))))
    sat = 0.8 * float(np.nanmax(a))
    pk = (hp == _ndi.maximum_filter(hp, 9)) & (hp > 30 * max(s, 1e-6))
    ys, xs = np.nonzero(pk)
    keep = (ys > 8) & (xs > 8) & (ys < lum.shape[0] - 8) & (xs < lum.shape[1] - 8)
    ys, xs = ys[keep], xs[keep]
    order = np.argsort(-hp[ys, xs], kind="stable")[:3000]
    ys, xs = ys[order], xs[order]
    yy, xx = np.mgrid[-6:7, -6:7]
    rr = np.hypot(yy, xx)
    ap, an = rr <= 1.5, (rr >= 4) & (rr <= 6)
    every = [p for pls in planes.values() for p in pls]
    ratios = []
    for y, x in zip(ys, xs):
        if max(float(p[y - 1:y + 2, x - 1:x + 2].max()) for p in every) >= sat:
            continue
        f = []
        for P in (R, G, B):
            cut = P[y - 6:y + 7, x - 6:x + 7]
            f.append(cut[ap].sum() - np.median(cut[an]) * ap.sum())
        if min(f) > 0:
            ratios.append((f[1] / f[0], f[1] / f[2]))
    if len(ratios) < 20:
        return None
    r = np.median(np.array(ratios), axis=0)
    if not (np.all(np.isfinite(r)) and np.all(r > 0)):
        return None
    return float(r[0]), float(r[1])


def bilinear(cfa, pattern: str, xp=np, ndi=_ndi):
    """回傳 (3, H, W) 的 R, G, B。"""
    out = xp.empty((3,) + tuple(cfa.shape), xp.float32)
    for i, (color, k) in enumerate((("R", _K_RB), ("G", _K_G), ("B", _K_RB))):
        out[i] = ndi.convolve(_sparse(cfa, pattern, color, xp), xp.asarray(k), mode="mirror")
    return out


# X-Trans 色差內插的權重（可分離的二項式核）：綠用 3×3（每個 3×3 都有綠），色差用 7×7（每個 7×7 都有紅與藍）
_W_G = np.array([1, 2, 1], np.float32)
_W_D = np.array([1, 6, 15, 20, 15, 6, 1], np.float32)


def _smooth(a, w, xp, ndi):
    w = xp.asarray(w)
    return ndi.convolve1d(ndi.convolve1d(a, w, axis=0, mode="mirror"), w, axis=1, mode="mirror")


def _nconv(values, mask, w, xp, ndi):
    """正規化卷積：只用 mask 上的像素做加權平均（權重和永遠大於 0：核夠大，每個窗都有這個顏色）。"""
    return _smooth(values * mask, w, xp, ndi) / _smooth(mask, w, xp, ndi)


def xtrans_colordiff(data, pattern: str, xp=np, ndi=_ndi, wb: tuple[float, float] | None = None):
    """X-Trans 解馬賽克：先內插完整的綠（綠佔 55%），再內插 R−G、B−G 的「色差」，加回綠。
    色差在星點邊緣變化比各色本身平緩得多。與 LibRaw 的 Markesteijn 3-pass 比：一樣銳利、雜訊較低、
    不會在低訊噪比的背景做出迷宮紋；星點色彩略遜（富士 X-E5 實拍比較，SPEC §10.11）。輸入的起點必須對齊 6×6 週期。

    wb：(紅, 藍) 相對綠的白平衡增益。色差平緩的前提是各色大致平衡；沒做白平衡的原始資料裡紅約只有綠的一半，
    R−G 在星點是一個陡的負峰，平滑後紅與藍比綠窄，亮星周圍出現綠圈。所以先乘增益再內插、最後除回去
    （輸出仍是原始色彩，同 LibRaw 在解馬賽克前先套白平衡）。None = 不調整。
    回傳 (3, H, W) 的 R, G, B；原本就是這個顏色的像素保持原值。"""
    data = xp.asarray(data, xp.float32)
    ch = cfa.channel_map(pattern, tuple(data.shape), xp)
    work = data
    if wb is not None:
        gain = xp.asarray(np.array([wb[0], 1.0, wb[1]], np.float32))[ch]
        work = data * gain
    m_g = (ch == 1).astype(xp.float32)
    out = xp.empty((3,) + tuple(data.shape), xp.float32)
    g = xp.where(ch == 1, work, _nconv(work, m_g, _W_G, xp, ndi))
    out[1] = g
    diff = work - g
    for i, c in enumerate((0, 2)):
        m = (ch == c).astype(xp.float32)
        est = g + _nconv(diff, m, _W_D, xp, ndi)
        if wb is not None:
            est = est / xp.float32(wb[i])
        out[c] = xp.where(ch == c, data, est)
    return out


def demosaic(data, pattern: str, xp=np, ndi=_ndi, wb: tuple[float, float] | None = None):
    """依排列選解馬賽克的方法：Bayer 用 RCD（wb：星點白平衡，`bayer_wb`；0.4 以前是 bilinear），
    X-Trans 用色差內插（wb：RAW 的相機白平衡）。回傳 (3, H, W)。"""
    if cfa.is_xtrans(pattern):
        return xtrans_colordiff(data, pattern, xp, ndi, wb)
    return bayer_wb(data, pattern, wb, xp, ndi)


def margin(pattern: str | None) -> int:
    """分段解馬賽克時段落外要多讀的像素數，段落內才跟整張一起做一樣（沒有接縫）。"""
    return RCD_RADIUS if pattern and not cfa.is_xtrans(pattern) else 0
