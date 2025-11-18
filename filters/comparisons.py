"""
So sánh hiệu năng giữa lọc không gian và lọc miền tần số.
"""

from .spatial_filters import (
    apply_spatial_lowpass,
    apply_spatial_highpass
)
from .frequency_filters import (
    build_lowpass_mask,
    build_highpass_mask,
    apply_frequency_filter_with_runtime
)
from .metrics import (
    measure_runtime,
    evaluate_filter_pair
)


def compare_lowpass_methods(img, kernel_size, filter_type, cutoff, order=2):
    """
        Chức năng:
            Đo thời gian và chất lượng giữa lọc làm trơn không gian và tần số.
        Nhận vào:
            img: Ảnh BGR gốc.
            kernel_size: Kích thước kernel không gian.
            filter_type: Loại lọc tần số ('ideal'/'butterworth'/'gaussian').
            cutoff: Bán kính cắt trong miền tần số.
            order: Bậc Butterworth (nếu dùng).
        Trả về:
            Dict chứa ảnh kết quả, phổ và các số đo.
    """
    (spatial_result, spatial_time) = measure_runtime(apply_spatial_lowpass, img, kernel_size)
    mask = build_lowpass_mask(img.shape[:2], filter_type, cutoff, order)
    freq_result, spectrum, freq_time = apply_frequency_filter_with_runtime(img, mask)
    metrics = evaluate_filter_pair(img, spatial_result, freq_result)
    return {
        'spatial_image': spatial_result,
        'frequency_image': freq_result,
        'spectrum': spectrum,
        'spatial_time_ms': spatial_time,
        'frequency_time_ms': freq_time,
        'metrics': metrics
    }


def compare_highpass_methods(img, sigma, filter_type, cutoff, order=2, band=None):
    """
        Chức năng:
            So sánh lọc làm sắc nét không gian và tần số.
        Nhận vào:
            img: Ảnh BGR gốc.
            sigma: Sigma dùng cho unsharp mask.
            filter_type: Loại lọc tần số ('ideal','butterworth','gaussian','laplacian','bandpass','bandstop').
            cutoff: Bán kính chính cho bộ lọc.
            order: Bậc Butterworth.
            band: Tuple (low, high) cho bandpass/stop.
        Trả về:
            Dict chứa ảnh kết quả, phổ và số đo.
    """
    (spatial_result, spatial_time) = measure_runtime(apply_spatial_highpass, img, sigma)
    mask = build_highpass_mask(img.shape[:2], filter_type, cutoff, order, band=band)
    freq_result, spectrum, freq_time = apply_frequency_filter_with_runtime(img, mask)
    metrics = evaluate_filter_pair(img, spatial_result, freq_result)
    return {
        'spatial_image': spatial_result,
        'frequency_image': freq_result,
        'spectrum': spectrum,
        'spatial_time_ms': spatial_time,
        'frequency_time_ms': freq_time,
        'metrics': metrics
    }