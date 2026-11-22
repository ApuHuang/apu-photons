"""運算後端：CPU（NumPy / SciPy）或 NVIDIA GPU（CuPy）。

整合與 drizzle 的程式碼只寫一份，透過 `xp`（陣列模組）與 `ndi`（ndimage）切換。
沒有 CuPy 或沒有 NVIDIA 顯示卡時自動用 CPU；Mac 一律 CPU。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from types import ModuleType

import numpy as np
import scipy.ndimage as _scipy_ndi

from .i18n import Msg


@dataclass(frozen=True)
class Backend:
    name: str            # "cpu" 或 "cuda"
    xp: ModuleType
    ndi: ModuleType
    device: str = ""

    @property
    def gpu(self) -> bool:
        return self.name == "cuda"

    def asarray(self, a, dtype=None):
        return self.xp.asarray(a, dtype=dtype)

    def to_numpy(self, a) -> np.ndarray:
        return a.get() if self.gpu else np.asarray(a)

    def free(self) -> None:
        if self.gpu:
            self.xp.get_default_memory_pool().free_all_blocks()

    @staticmethod
    def is_oom(exc: BaseException) -> bool:
        """這個例外是不是 GPU 記憶體不足（CuPy 的 OutOfMemoryError，或驅動程式的 CUDA_ERROR_OUT_OF_MEMORY）。"""
        text = f"{type(exc).__name__} {exc}".lower()
        return "outofmemory" in text or "out of memory" in text or "out_of_memory" in text

    def fit_rows(self, rows: int, peak_bytes_per_row: int, floor: int = 8) -> int:
        """GPU 分段：照舊估的列數（rows）放得進顯示卡就不動（結果跟以前逐位元相同），放不下才縮到放得下。
        peak_bytes_per_row：一列實際用到的最大記憶體（實測，見 combine.GPU_PEAK_BYTES）。用剩下記憶體的 GPU_FILL。"""
        free = self.memory_bytes() or 0
        cap = int(free * GPU_FILL) // max(1, int(peak_bytes_per_row))
        return int(max(floor, min(rows, cap)))

    def memory_bytes(self) -> int | None:
        """GPU 目前可用的記憶體。"""
        if not self.gpu:
            return None
        free, _total = self.xp.cuda.runtime.memGetInfo()
        return int(free)


# 分段最多用顯示卡剩下記憶體的這個比例（CuPy 載入 kernel 也要一點記憶體；在那時候不足，同一個行程裡之後的
# CUDA 呼叫都會失敗，重試救不回來——2026-11-22 D810 實測）
GPU_FILL = 0.8

CPU = Backend("cpu", np, _scipy_ndi)
# 最近一次 GPU 偵測失敗的原因（給錯誤訊息與介面顯示）
last_error: str | Msg | None = None


def _try_cuda() -> Backend | None:
    global last_error
    try:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # 用 pip 的 CUDA 函式庫時 CuPy 會抱怨找不到 CUDA_PATH，不影響
            import cupy as cp
            import cupyx.scipy.ndimage as cndi

        if cp.cuda.runtime.getDeviceCount() < 1:
            last_error = Msg("msg.no_gpu")
            return None
        props = cp.cuda.runtime.getDeviceProperties(0)
        cp.asarray([1.0]).sum()  # 真的能跑才算
        name = props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])
        return Backend("cuda", cp, cndi, name)
    except Exception as exc:  # noqa: BLE001  CuPy 沒裝、驅動不合、CUDA 函式庫缺，一律退回 CPU
        last_error = f"{type(exc).__name__}: {exc}"
        return None


def select(mode: str = "auto") -> Backend:
    """mode：auto（有 GPU 就用）、gpu（沒有就報錯）、cpu。環境變數 APU_PHOTONS_GPU=0 可強制關閉。"""
    if mode == "cpu" or os.environ.get("APU_PHOTONS_GPU") == "0":
        return CPU
    be = _try_cuda()
    if be is None and mode == "gpu":
        raise RuntimeError(Msg("msg.gpu_required", error=last_error))
    return be or CPU


def default_workers() -> int:
    """CPU 平行處理數：保留一個核心給系統與介面。"""
    return max(1, (os.cpu_count() or 2) - 1)
