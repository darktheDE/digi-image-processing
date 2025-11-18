"""
Image utilities for GUI operations
"""

import cv2
import tkinter as tk
from PIL import Image, ImageTk


def display_image(img_array, canvas, max_size=380):
    """
    Display numpy array image on tkinter canvas
    
    Args:
        img_array: Image as numpy array (RGB format)
        canvas: Tkinter canvas widget
        max_size: Maximum size for display (default 380)
    """
    # Resize image to fit canvas
    height, width = img_array.shape[:2]
    
    if height > width:
        new_height = max_size
        new_width = int(width * (max_size / height))
    else:
        new_width = max_size
        new_height = int(height * (max_size / width))
    
    img_resized = cv2.resize(img_array, (new_width, new_height))
    
    # Convert to PIL Image then to ImageTk
    img_pil = Image.fromarray(img_resized)
    img_tk = ImageTk.PhotoImage(img_pil)
    
    # Display on canvas
    canvas.delete("all")
    canvas.create_image(max_size//2, max_size//2, image=img_tk, anchor=tk.CENTER)
    canvas.image = img_tk  # Keep reference to prevent garbage collection
