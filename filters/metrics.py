"""
Các tiện ích đo chất lượng và thời gian lọc.
"""

import time
import numpy as np
import cv2
try:
    from skimage.metrics import structural_similarity as ssim
except Exception:  # pragma: no cover - optional dependency
    ssim = None


def measure_runtime(func, *args, **kwargs):
    """
        Chức năng:
            Đo thời gian thực thi của một hàm xử lý ảnh.
        Nhận vào:
            func: Hàm cần đo.
            *args, **kwargs: Tham số truyền vào hàm.
        Trả về:
            Tuple (kết quả hàm, thời gian mili giây).
    """
    start = time.perf_counter()
    result = func(*args, **kwargs)
    elapsed = (time.perf_counter() - start) * 1000.0
    return result, elapsed


def compute_psnr(reference, target):
    """
        Chức năng:
            Tính PSNR giữa hai ảnh xám.
        Nhận vào:
            reference: Ảnh gốc tham chiếu.
            target: Ảnh kết quả.
        Trả về:
            Giá trị PSNR (dB).
    """
    ref = reference.astype(np.float32)
    tgt = target.astype(np.float32)
    mse = np.mean((ref - tgt) ** 2)
    if mse == 0:
        return float('inf')
    return 10 * np.log10((255 ** 2) / mse)


def compute_ssim(reference, target):
    """
        Chức năng:
            Tính SSIM giữa hai ảnh xám.
        Nhận vào:
            reference: Ảnh gốc tham chiếu.
            target: Ảnh kết quả.
        Trả về:
            Giá trị SSIM trong [0,1].
    """
    if ssim is None:
        return float('nan')
    ref = reference.astype(np.uint8)
    tgt = target.astype(np.uint8)
    return ssim(ref, tgt)


def evaluate_filter_pair(original, spatial_result, freq_result):
    """
        Chức năng:
            So sánh chất lượng giữa hai kết quả lọc so với ảnh gốc.
        Nhận vào:
            original: Ảnh gốc BGR.
            spatial_result: Ảnh sau lọc không gian BGR.
            freq_result: Ảnh sau lọc tần số BGR.
        Trả về:
            Dict chứa PSNR/SSIM cho từng phương pháp.
    """
    gray_orig = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    gray_spatial = cv2.cvtColor(spatial_result, cv2.COLOR_BGR2GRAY)
    gray_freq = cv2.cvtColor(freq_result, cv2.COLOR_BGR2GRAY)

    return {
        'spatial_psnr': compute_psnr(gray_orig, gray_spatial),
        'freq_psnr': compute_psnr(gray_orig, gray_freq),
        'spatial_ssim': compute_ssim(gray_orig, gray_spatial),
        'freq_ssim': compute_ssim(gray_orig, gray_freq)
    }
