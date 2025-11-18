"""
Frequency domain utilities and filters
"""

import time
import cv2
import numpy as np


def _to_float32(signal):
    return np.asarray(signal, dtype=np.float32)


def _distance_matrix(shape):
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    y = np.arange(rows) - crow
    x = np.arange(cols) - ccol
    xx, yy = np.meshgrid(x, y)
    return np.sqrt(xx ** 2 + yy ** 2)


def _ensure_mask_dims(mask, shape):
    mask = mask.astype(np.float32)
    if mask.shape != shape:
        raise ValueError("Mask shape must match image shape")
    return mask[..., np.newaxis]


def forward_fft_1d(signal):
    """
        Chức năng:
            Tính DFT 1D bằng cv2 để phân tích tín hiệu hàng.
        Nhận vào:
            signal: Mảng 1D dạng list hoặc numpy.
        Trả về:
            Mảng phức (N x 2) biểu diễn phổ tần số.
    """
    vector = _to_float32(signal).reshape(-1, 1)
    spectrum = cv2.dft(vector, flags=cv2.DFT_COMPLEX_OUTPUT)
    return spectrum[:, 0, :]


def inverse_fft_1d(spectrum):
    """
        Chức năng:
            Tính IDFT 1D để tái tạo tín hiệu thời gian.
        Nhận vào:
            spectrum: Mảng phức (N x 2) sau DFT.
        Trả về:
            Mảng 1D float32 trong miền thời gian.
    """
    reshaped = spectrum.reshape(-1, 1, 2)
    signal = cv2.idft(reshaped, flags=cv2.DFT_REAL_OUTPUT | cv2.DFT_SCALE)
    return signal[:, 0]


def forward_fft_2d(gray_image):
    """
        Chức năng:
            Tính DFT 2D (đã dịch tâm) của ảnh xám bằng cv2.
        Nhận vào:
            gray_image: Ảnh xám numpy float/uint8.
        Trả về:
            Phổ phức đã dịch tâm dạng (H, W, 2).
    """
    float_img = _to_float32(gray_image)
    dft = cv2.dft(float_img, flags=cv2.DFT_COMPLEX_OUTPUT)
    return np.fft.fftshift(dft)


def inverse_fft_2d(shifted_freq):
    """
        Chức năng:
            Tính IDFT 2D để đưa ảnh về miền không gian.
        Nhận vào:
            shifted_freq: Phổ phức đã dịch tâm (H, W, 2).
        Trả về:
            Ảnh uint8 đã tái tạo.
    """
    unshifted = np.fft.ifftshift(shifted_freq)
    image_back = cv2.idft(unshifted, flags=cv2.DFT_REAL_OUTPUT | cv2.DFT_SCALE)
    return np.clip(image_back, 0, 255).astype(np.uint8)


def ideal_lowpass_filter(shape, cutoff):
    """
        Chức năng:
            Tạo bộ lọc thông thấp lý tưởng.
        Nhận vào:
            shape: (rows, cols) của ảnh hoặc phổ.
            cutoff: Bán kính cắt.
        Trả về:
            Mặt nạ float32 giá trị 0-1.
    """
    distance = _distance_matrix(shape)
    return (distance <= cutoff).astype(np.float32)


def ideal_highpass_filter(shape, cutoff):
    """
        Chức năng:
            Tạo bộ lọc thông cao lý tưởng.
        Nhận vào:
            shape: (rows, cols) của ảnh hoặc phổ.
            cutoff: Bán kính cắt.
        Trả về:
            Mặt nạ float32 giữ lại dải cao tần.
    """
    return 1.0 - ideal_lowpass_filter(shape, cutoff)


def butterworth_lowpass_filter(shape, cutoff, order=2):
    """
        Chức năng:
            Tạo bộ lọc thông thấp Butterworth.
        Nhận vào:
            shape: (rows, cols) của ảnh hoặc phổ.
            cutoff: Bán kính cắt.
            order: Bậc lọc.
        Trả về:
            Mặt nạ float32 liên tục 0-1.
    """
    if cutoff <= 0:
        return np.zeros(shape, dtype=np.float32)
    distance = _distance_matrix(shape)
    with np.errstate(divide='ignore', invalid='ignore'):
        response = 1 / (1 + (distance / cutoff) ** (2 * order))
    return response.astype(np.float32)


def butterworth_highpass_filter(shape, cutoff, order=2):
    """
        Chức năng:
            Tạo bộ lọc thông cao Butterworth.
        Nhận vào:
            shape: (rows, cols) của ảnh hoặc phổ.
            cutoff: Bán kính cắt.
            order: Bậc lọc.
        Trả về:
            Mặt nạ float32 mạnh ở vùng cao tần.
    """
    low = butterworth_lowpass_filter(shape, cutoff, order)
    return (1.0 - low).astype(np.float32)


def gaussian_lowpass_filter(shape, cutoff):
    """
        Chức năng:
            Tạo bộ lọc thông thấp Gaussian.
        Nhận vào:
            shape: (rows, cols) của ảnh hoặc phổ.
            cutoff: Bán kính tương đương sigma.
        Trả về:
            Mặt nạ float32 0-1.
    """
    if cutoff <= 0:
        return np.zeros(shape, dtype=np.float32)
    distance = _distance_matrix(shape)
    response = np.exp(-(distance ** 2) / (2 * (cutoff ** 2)))
    return response.astype(np.float32)


def gaussian_highpass_filter(shape, cutoff):
    """
        Chức năng:
            Tạo bộ lọc thông cao Gaussian.
        Nhận vào:
            shape: (rows, cols) của ảnh hoặc phổ.
            cutoff: Bán kính tương đương sigma.
        Trả về:
            Mặt nạ float32 ưu tiên cao tần.
    """
    low = gaussian_lowpass_filter(shape, cutoff)
    return (1.0 - low).astype(np.float32)


def laplacian_highpass_filter(shape):
    """
        Chức năng:
            Tạo bộ lọc Laplacian trong miền tần số để tăng cường biên.
        Nhận vào:
            shape: (rows, cols) của ảnh hoặc phổ.
        Trả về:
            Mặt nạ float32 đã chuẩn hóa.
    """
    distance = _distance_matrix(shape)
    normalized = distance ** 2
    normalized /= normalized.max() if normalized.max() != 0 else 1
    return normalized.astype(np.float32)


def ideal_bandpass_filter(shape, low_cutoff, high_cutoff):
    """
        Chức năng:
            Tạo bộ lọc thông khe lý tưởng.
        Nhận vào:
            shape: (rows, cols) của ảnh hoặc phổ.
            low_cutoff: Bán kính thấp.
            high_cutoff: Bán kính cao.
        Trả về:
            Mặt nạ float32 giữ lại dải giữa.
    """
    if high_cutoff <= low_cutoff:
        return np.zeros(shape, dtype=np.float32)
    low = ideal_lowpass_filter(shape, high_cutoff)
    high = ideal_lowpass_filter(shape, low_cutoff)
    return (low - high).clip(0, 1).astype(np.float32)


def ideal_bandstop_filter(shape, low_cutoff, high_cutoff):
    """
        Chức năng:
            Tạo bộ lọc chặn khe lý tưởng.
        Nhận vào:
            shape: (rows, cols) của ảnh hoặc phổ.
            low_cutoff: Bán kính thấp.
            high_cutoff: Bán kính cao.
        Trả về:
            Mặt nạ float32 loại bỏ dải giữa.
    """
    return (1.0 - ideal_bandpass_filter(shape, low_cutoff, high_cutoff)).astype(np.float32)


def build_lowpass_mask(shape, filter_type, cutoff, order=2):
    """
        Chức năng:
            Sinh mặt nạ thông thấp dựa trên loại lọc chọn sẵn.
        Nhận vào:
            shape: Kích thước (rows, cols).
            filter_type: 'ideal' | 'butterworth' | 'gaussian'.
            cutoff: Bán kính cắt.
            order: Bậc Butterworth.
        Trả về:
            Mặt nạ float32 tương ứng.
    """
    ft = filter_type.lower()
    if ft == 'ideal':
        return ideal_lowpass_filter(shape, cutoff)
    if ft == 'butterworth':
        return butterworth_lowpass_filter(shape, cutoff, order)
    if ft == 'gaussian':
        return gaussian_lowpass_filter(shape, cutoff)
    raise ValueError(f"Unsupported lowpass filter type: {filter_type}")


def build_highpass_mask(shape, filter_type, cutoff, order=2, band=None):
    """
        Chức năng:
            Sinh mặt nạ thông cao/band dựa trên loại lọc.
        Nhận vào:
            shape: Kích thước (rows, cols).
            filter_type: 'ideal' | 'butterworth' | 'gaussian' | 'laplacian' | 'bandpass' | 'bandstop'.
            cutoff: Bán kính hoặc ngưỡng chính.
            order: Bậc Butterworth.
            band: Tuple (low, high) cho bandpass/bandstop.
        Trả về:
            Mặt nạ float32 tương ứng.
    """
    ft = filter_type.lower()
    if ft == 'ideal':
        return ideal_highpass_filter(shape, cutoff)
    if ft == 'butterworth':
        return butterworth_highpass_filter(shape, cutoff, order)
    if ft == 'gaussian':
        return gaussian_highpass_filter(shape, cutoff)
    if ft == 'laplacian':
        return laplacian_highpass_filter(shape)
    if ft in {'bandpass', 'bandstop'}:
        if band is None:
            band = (max(1, cutoff // 2), cutoff)
        low, high = sorted(band)
        if ft == 'bandpass':
            return ideal_bandpass_filter(shape, low, high)
        return ideal_bandstop_filter(shape, low, high)
    raise ValueError(f"Unsupported highpass filter type: {filter_type}")


def apply_frequency_filter(img, mask):
    """
        Chức năng:
            Áp dụng mặt nạ tần số cho ảnh đầu vào.
        Nhận vào:
            img: Ảnh BGR hoặc xám.
            mask: Mặt nạ float32 cùng kích thước.
        Trả về:
            Tuple (ảnh BGR kết quả, ảnh phổ để hiển thị).
    """
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    shifted = forward_fft_2d(gray)
    mask_3d = _ensure_mask_dims(mask, gray.shape)
    filtered = shifted * mask_3d
    restored = inverse_fft_2d(filtered)
    spectrum = cv2.magnitude(filtered[:, :, 0], filtered[:, :, 1])
    spectrum = np.log(spectrum + 1)
    max_spec = spectrum.max()
    if max_spec > 0:
        spectrum = np.clip((spectrum / max_spec) * 255.0, 0, 255)
    spectrum = spectrum.astype(np.uint8)

    if img.ndim == 3:
        restored = cv2.cvtColor(restored, cv2.COLOR_GRAY2BGR)

    return restored, spectrum


def apply_frequency_filter_with_runtime(img, mask):
    """
        Chức năng:
            Đo thời gian áp dụng bộ lọc tần số.
        Nhận vào:
            img: Ảnh BGR hoặc xám.
            mask: Mặt nạ float32.
        Trả về:
            Tuple (ảnh kết quả, phổ, thời gian mili giây).
    """
    start = time.perf_counter()
    restored, spectrum = apply_frequency_filter(img, mask)
    elapsed = (time.perf_counter() - start) * 1000.0
    return restored, spectrum, elapsed