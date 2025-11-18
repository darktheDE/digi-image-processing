"""
Spatial Domain Filters (Manual Implementation)
- Median Filter
- Max Filter
- Min Filter
- Box Filter (Average)
- Gaussian Filter
"""

import cv2
import numpy as np

LAPLACIAN_KERNEL = np.array([
    [1, 1, 1],
    [1, -8, 1],
    [1, 1, 1]
], dtype=np.float64)

SOBEL_X_KERNEL = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
], dtype=np.float64)

SOBEL_Y_KERNEL = np.array([
    [-1, -2, -1],
    [0, 0, 0],
    [1, 2, 1]
], dtype=np.float64)


def get_padded_image(img, pad_size):
    """
    Add padding to image for border handling using replication
    
    Args:
        img: Input image (can be grayscale or color)
        pad_size: Number of pixels to pad on each side
    
    Returns:
        Padded image
    """
    height, width = img.shape[:2]
    
    if len(img.shape) == 3:
        # Color image
        padded = np.zeros((height + 2*pad_size, width + 2*pad_size, img.shape[2]), dtype=img.dtype)
        padded[pad_size:height+pad_size, pad_size:width+pad_size] = img
        
        # Replicate border pixels
        padded[:pad_size, pad_size:width+pad_size] = img[0:1, :]
        padded[height+pad_size:, pad_size:width+pad_size] = img[-1:, :]
        padded[pad_size:height+pad_size, :pad_size] = img[:, 0:1]
        padded[pad_size:height+pad_size, width+pad_size:] = img[:, -1:]
    else:
        # Grayscale image
        padded = np.zeros((height + 2*pad_size, width + 2*pad_size), dtype=img.dtype)
        padded[pad_size:height+pad_size, pad_size:width+pad_size] = img
        
        # Replicate border pixels
        padded[:pad_size, pad_size:width+pad_size] = img[0:1, :]
        padded[height+pad_size:, pad_size:width+pad_size] = img[-1:, :]
        padded[pad_size:height+pad_size, :pad_size] = img[:, 0:1]
        padded[pad_size:height+pad_size, width+pad_size:] = img[:, -1:]
    
    return padded


def apply_median_filter(img, kernel_size):
    """
    Apply median filter - removes salt-and-pepper noise
    
    Args:
        img: Input image (BGR format)
        kernel_size: Size of the kernel (must be odd)
    
    Returns:
        Filtered image
    """
    # Ensure kernel size is odd
    if kernel_size % 2 == 0:
        kernel_size += 1
    
    pad_size = kernel_size // 2
    height, width = img.shape[:2]
    result = np.zeros_like(img)
    
    # Process each channel separately
    for channel in range(3):
        channel_img = img[:, :, channel]
        padded = get_padded_image(channel_img, pad_size)
        
        # Apply median filter
        for row in range(height):
            for col in range(width):
                neighborhood = padded[row:row+kernel_size, col:col+kernel_size]
                median_value = np.median(neighborhood)
                result[row, col, channel] = median_value
    
    return result.astype(np.uint8)


def apply_max_filter(img, kernel_size):
    """
    Apply max filter - dilates bright regions
    
    Args:
        img: Input image (BGR format)
        kernel_size: Size of the kernel (must be odd)
    
    Returns:
        Filtered image
    """
    # Ensure kernel size is odd
    if kernel_size % 2 == 0:
        kernel_size += 1
    
    pad_size = kernel_size // 2
    height, width = img.shape[:2]
    result = np.zeros_like(img)
    
    # Process each channel separately
    for channel in range(3):
        channel_img = img[:, :, channel]
        padded = get_padded_image(channel_img, pad_size)
        
        # Apply max filter
        for row in range(height):
            for col in range(width):
                neighborhood = padded[row:row+kernel_size, col:col+kernel_size]
                max_value = np.max(neighborhood)
                result[row, col, channel] = max_value
    
    return result.astype(np.uint8)


def apply_min_filter(img, kernel_size):
    """
    Apply min filter - dilates dark regions
    
    Args:
        img: Input image (BGR format)
        kernel_size: Size of the kernel (must be odd)
    
    Returns:
        Filtered image
    """
    # Ensure kernel size is odd
    if kernel_size % 2 == 0:
        kernel_size += 1
    
    pad_size = kernel_size // 2
    height, width = img.shape[:2]
    result = np.zeros_like(img)
    
    # Process each channel separately
    for channel in range(3):
        channel_img = img[:, :, channel]
        padded = get_padded_image(channel_img, pad_size)
        
        # Apply min filter
        for row in range(height):
            for col in range(width):
                neighborhood = padded[row:row+kernel_size, col:col+kernel_size]
                min_value = np.min(neighborhood)
                result[row, col, channel] = min_value
    
    return result.astype(np.uint8)


def apply_box_filter(img, kernel_size):
    """
    Apply box filter - simple averaging filter for smoothing
    
    Args:
        img: Input image (BGR format)
        kernel_size: Size of the kernel (must be odd)
    
    Returns:
        Filtered image
    """
    # Ensure kernel size is odd
    if kernel_size % 2 == 0:
        kernel_size += 1
    
    pad_size = kernel_size // 2
    height, width = img.shape[:2]
    result = np.zeros_like(img, dtype=np.float32)
    
    # Process each channel separately
    for channel in range(3):
        channel_img = img[:, :, channel]
        padded = get_padded_image(channel_img, pad_size)
        
        # Apply box filter (averaging)
        for row in range(height):
            for col in range(width):
                neighborhood = padded[row:row+kernel_size, col:col+kernel_size]
                avg_value = np.sum(neighborhood) / (kernel_size * kernel_size)
                result[row, col, channel] = avg_value
    
    return np.clip(result, 0, 255).astype(np.uint8)


def create_gaussian_kernel(kernel_size, sigma):
    """
    Create a Gaussian kernel manually
    
    Args:
        kernel_size: Size of the kernel
        sigma: Standard deviation
    
    Returns:
        Normalized Gaussian kernel
    """
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    center = kernel_size // 2
    
    # Calculate Gaussian values
    sum_values = 0.0
    for i in range(kernel_size):
        for j in range(kernel_size):
            x = i - center
            y = j - center
            
            # Gaussian formula: G(x,y) = exp(-(x^2 + y^2)/(2*sigma^2))
            exponent = -(x*x + y*y) / (2 * sigma * sigma)
            kernel[i, j] = np.exp(exponent)
            sum_values += kernel[i, j]
    
    # Normalize kernel so sum equals 1
    kernel = kernel / sum_values
    
    return kernel


def apply_gaussian_filter(img, kernel_size):
    """
    Apply Gaussian filter - weighted averaging for smoothing
    
    Args:
        img: Input image (BGR format)
        kernel_size: Size of the kernel (must be odd)
    
    Returns:
        Filtered image and sigma value used
    """
    # Ensure kernel size is odd
    if kernel_size % 2 == 0:
        kernel_size += 1
    
    # Calculate sigma based on kernel size
    sigma = kernel_size / 6.0
    
    # Create Gaussian kernel
    gaussian_kernel = create_gaussian_kernel(kernel_size, sigma)
    
    pad_size = kernel_size // 2
    height, width = img.shape[:2]
    result = np.zeros_like(img, dtype=np.float32)
    
    # Process each channel separately
    for channel in range(3):
        channel_img = img[:, :, channel]
        padded = get_padded_image(channel_img, pad_size)
        
        # Apply Gaussian filter
        for row in range(height):
            for col in range(width):
                neighborhood = padded[row:row+kernel_size, col:col+kernel_size]
                
                # Apply weighted average using Gaussian kernel
                weighted_sum = 0.0
                for k_row in range(kernel_size):
                    for k_col in range(kernel_size):
                        weighted_sum += neighborhood[k_row, k_col] * gaussian_kernel[k_row, k_col]
                
                result[row, col, channel] = weighted_sum
    
    return np.clip(result, 0, 255).astype(np.uint8), sigma


def apply_spatial_lowpass(img, kernel_size):
    """
        Chức năng:
            Tạo ảnh làm mịn không gian bằng bộ lọc trung bình.
        Nhận vào:
            img: Ảnh BGR đầu vào.
            kernel_size: Kích thước kernel lẻ.
        Trả về:
            Ảnh BGR đã làm trơn.
    """
    if kernel_size % 2 == 0:
        kernel_size += 1
    blurred = cv2.blur(img, (kernel_size, kernel_size))
    return np.clip(blurred, 0, 255).astype(np.uint8)


def apply_spatial_highpass(img, sigma):
    """
        Chức năng:
            Làm sắc nét ảnh bằng phép trừ Gaussian (Unsharp Mask).
        Nhận vào:
            img: Ảnh BGR đầu vào.
            sigma: Độ lệch chuẩn của Gaussian blur.
        Trả về:
            Ảnh BGR sau tăng cường biên.
    """
    if sigma <= 0:
        sigma = 0.1
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    sharpened = cv2.addWeighted(img, 2.0, blurred, -1.0, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def _normalize_to_uint8(data):
    data = np.nan_to_num(data)
    data_shifted = data - data.min()
    max_val = data_shifted.max()
    if max_val == 0:
        return np.zeros_like(data_shifted, dtype=np.uint8)
    scaled = (data_shifted / max_val) * 255.0
    return np.clip(scaled, 0, 255).astype(np.uint8)


def convolve_grayscale(image, kernel):
    """
        Chức năng:
            Thực hiện tích chập thủ công trên ảnh xám với kernel tùy ý.
        Nhận vào:
            image: Ảnh xám dạng numpy.
            kernel: Ma trận lọc 2D kích thước lẻ.
        Trả về:
            Ảnh xám float64 sau khi áp dụng phép lọc.
    """
    k_height, k_width = kernel.shape
    pad_size = k_height // 2
    padded = get_padded_image(image, pad_size)
    height, width = image.shape
    result = np.zeros((height, width), dtype=np.float64)

    for row in range(height):
        for col in range(width):
            region = padded[row:row+k_height, col:col+k_width]
            result[row, col] = np.sum(region * kernel)

    return result


def run_combining_enhancement(img, kernel_size=5, gamma_value=0.5):
    """
        Chức năng:
            Tái tạo chuỗi Combining Spatial Enhancement gồm Laplacian, Sobel, box filter và power-law.
        Nhận vào:
            img: Ảnh màu BGR đầu vào.
            kernel_size: Kích thước kernel làm mịn Sobel (số lẻ).
            gamma_value: Tham số gamma cho bước power-law cuối.
        Trả về:
            Tuple (ảnh BGR kết quả, dict các bước trung gian để quan sát).
    """
    if kernel_size % 2 == 0:
        kernel_size += 1

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)

    laplacian = convolve_grayscale(gray, LAPLACIAN_KERNEL)
    sobel_x = convolve_grayscale(gray, SOBEL_X_KERNEL)
    sobel_y = convolve_grayscale(gray, SOBEL_Y_KERNEL)
    sobel_gradient = np.abs(sobel_x) + np.abs(sobel_y)

    box_kernel = np.ones((kernel_size, kernel_size), dtype=np.float64) / (kernel_size * kernel_size)
    sobel_smoothed = convolve_grayscale(sobel_gradient, box_kernel)

    smoothed_min = sobel_smoothed.min()
    smoothed_range = sobel_smoothed.max() - smoothed_min
    if smoothed_range == 0:
        sobel_mask = np.zeros_like(sobel_smoothed)
    else:
        sobel_mask = (sobel_smoothed - smoothed_min) / smoothed_range

    mask = laplacian * sobel_mask
    sharpened = gray + mask

    clipped = np.clip(sharpened, 0, 255)
    normalized = clipped / 255.0
    power_law = np.power(normalized, gamma_value) * 255.0
    final_uint8 = np.clip(power_law, 0, 255).astype(np.uint8)
    final_bgr = cv2.cvtColor(final_uint8, cv2.COLOR_GRAY2BGR)

    steps = {
        'a': _normalize_to_uint8(gray),
        'b': _normalize_to_uint8(laplacian),
        'c': _normalize_to_uint8(gray + laplacian),
        'd': _normalize_to_uint8(sobel_gradient),
        'e': _normalize_to_uint8(sobel_smoothed),
        'f': _normalize_to_uint8(mask),
        'g': _normalize_to_uint8(sharpened),
        'h': final_uint8
    }

    return final_bgr, steps
