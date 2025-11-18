"""
Histogram-based image processing functions
"""

import cv2


def apply_histogram_equalization(img):
    """
    Apply histogram equalization for contrast enhancement
    
    Args:
        img: Input image (BGR format)
    
    Returns:
        Histogram equalized image
    """
    # Convert to YCrCb color space
    img_ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    
    # Equalize only the Y channel (luminance)
    img_ycrcb[:, :, 0] = cv2.equalizeHist(img_ycrcb[:, :, 0])
    
    # Convert back to BGR
    return cv2.cvtColor(img_ycrcb, cv2.COLOR_YCrCb2BGR)
