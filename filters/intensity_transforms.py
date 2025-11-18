"""
Intensity Transformation Functions
- Negative transformation
- Piecewise-linear transformation
- Logarithmic transformation
- Power-law (Gamma) transformation
"""

import numpy as np


def apply_negative_transform(img):
    """
    Biển đổi âm ảnh
    Sáng cao -> tối; nguoc lại
    Apply negative transformation: s = L - 1 - r
    
    Args:
        img: Input image (BGR format)
    
    Returns:
        Negative transformed image
    """
    return 255 - img


def apply_piecewise_linear(img, low_val, high_val):
    """
    Biển đổi tuyến tính từng phần.
    Apply piecewise-linear transformation (contrast stretching)
    Maps [low_val, high_val] to [0, 255]
    Các giá trị < low_val sẽ được map về 0
    Các giá trị > high_val sẽ được map về 255
    Mục tiêu: tăng cường độ tương phản trong khoảng [low_val, high_val]
    
    Args:
        img: Input image (BGR format)
        low_val: Lower threshold value
        high_val: Upper threshold value
    
    Returns:
        Piecewise-linear transformed image
    """
    img_float = img.astype(np.float32)
    output = np.zeros_like(img_float)
    
    # Below low_val -> map to 0
    mask1 = img_float < low_val
    output[mask1] = 0
    
    # Between low_val and high_val -> linear stretch
    mask2 = (img_float >= low_val) & (img_float <= high_val)
    output[mask2] = ((img_float[mask2] - low_val) / (high_val - low_val)) * 255
    
    # Above high_val -> map to 255
    mask3 = img_float > high_val
    output[mask3] = 255
    
    return np.clip(output, 0, 255).astype(np.uint8)


def apply_logarithmic_transform(img, c_value):
    """
    Biển đổi logarit
    Cải thiện chất lượng ảnh. Biển đổi ảnh đa mức xám.
    Sáng biển đổi nhẹ, tối thay đổi mạnh
    Apply logarithmic transformation: s = c * log(1 + r)
    
    Args:
        img: Input image (BGR format)
        c_value: Constant multiplier
    
    Returns:
        Logarithmic transformed image
    """
    img_float = img.astype(np.float32)
    log_transformed = c_value * np.log1p(img_float)
    
    # Normalize to 0-255 range
    log_transformed = np.clip(log_transformed, 0, 255)
    return log_transformed.astype(np.uint8)


def apply_gamma_transform(img, gamma_val):
    """
    Biển đổi lũy thừa
    Cải thiện chất lượng ảnh (Tăng cường ảnh). Ngăn vệt sáng tối.
    Gamma > 1: làm tối ảnh; Gamma < 1: làm sáng ảnh
    Apply power-law (gamma) transformation: s = c * r^gamma
    
    Args:
        img: Input image (BGR format)
        gamma_val: Gamma value
    
    Returns:
        Gamma transformed image
    """
    img_float = img.astype(np.float32)
    max_val = np.max(img_float)
    c = 255.0 / np.power(max_val, gamma_val) if max_val > 0 else 0
    gamma_corrected = c * np.power(img_float, gamma_val)
    return np.clip(gamma_corrected, 0, 255).astype(np.uint8)
