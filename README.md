# DIPR Image Enhancement
Tkinter GUI for the HCMUTE Digital Image Processing course; load a photo, preview spatial/frequency enhancements, and measure quality/runtime stats.

## Run
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install opencv-python numpy pillow matplotlib
python main.py
```

## Functions
- Intensity transforms: negative, piecewise linear, logarithmic, gamma
- Histogram equalization viewer
- Built-in cv2 filters: blur smoothing, Gaussian high-pass sharpening
- Custom manual filters: median/max/min/box/gaussian kernels
- Combining spatial enhancement pipeline (Laplacian→Sobel→mask→gamma)
- Frequency-domain filters (ideal/butterworth/gaussian/laplacian/band) with spectrum preview
- Comparison toolkit reporting spatial vs frequency runtime, PSNR, SSIM
