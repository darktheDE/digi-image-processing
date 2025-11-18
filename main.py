"""
Image Enhancement in Spatial Domain - Main Application
Student: Do Kien Hung - 23133030
Chapter 2 Homework - Digital Image Processing

This application demonstrates various image enhancement techniques:
- Negative transformation
- Piecewise-linear transformation
- Logarithmic transformation
- Power-law (Gamma) transformation
- Histogram equalization
- Low-pass filtering (smoothing)
- High-pass filtering (sharpening)
- Custom filters: Median, Max, Min, Box, Gaussian

Usage:
    python main.py
"""

import tkinter as tk
from gui import ImageProcessorGUI


def main():
    """Main function to run the application"""
    root = tk.Tk()
    app = ImageProcessorGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
