"""
Image Processor GUI - Main application window
Student: Do Kien Hung - 23133030
"""

import cv2
import numpy as np
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Import custom modules
from filters import (
    apply_negative_transform,
    apply_piecewise_linear,
    apply_logarithmic_transform,
    apply_gamma_transform,
    apply_histogram_equalization,
    apply_median_filter,
    apply_max_filter,
    apply_min_filter,
    apply_box_filter,
    apply_gaussian_filter,
    run_combining_enhancement,
    apply_spatial_lowpass,
    apply_spatial_highpass,
    build_lowpass_mask,
    build_highpass_mask,
    apply_frequency_filter_with_runtime,
    compare_lowpass_methods,
    compare_highpass_methods
)
from utils import display_image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IMAGE_PATH = PROJECT_ROOT / "input" / "sample.jpg"


class ImageProcessorGUI:
    """Main GUI class for image processing application"""
    
    def __init__(self, root_window):
        self.root = root_window
        self.root.title("Image Enhancement - Spatial Domain Processing")
        self.root.geometry("1400x800")

        self.theme = {
            "bg": "#f3f4f6",
            "panel": "#ffffff",
            "text": "#111827",
            "muted_text": "#6b7280",
            "border": "#e5e7eb",
            "primary": "#2563eb",
            "accent": "#14b8a6",
            "secondary": "#4b5563",
            "danger": "#dc2626"
        }
        self._configure_styles()
        
        # Store original and processed images
        self.original_img = None
        self.processed_img = None
        self.combining_steps = None
        self.frequency_spectrum = None
        self.comparison_summary_var = tk.StringVar(value="Run comparison to view stats.")
        
        # Initialize the GUI components
        self.setup_gui()
        self.load_default_image()

    def _configure_styles(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        self.root.configure(bg=self.theme["bg"])
        style.configure("TNotebook", background=self.theme["bg"], borderwidth=0)
        style.configure("TNotebook.Tab", padding=(12, 6), font=("Arial", 10))
        style.map("TNotebook.Tab", background=[("selected", self.theme["panel"])])

    def _create_section(self, parent, title):
        frame = tk.LabelFrame(
            parent,
            text=title,
            font=("Arial", 11, "bold"),
            bg=self.theme["panel"],
            fg=self.theme["text"],
            padx=12,
            pady=10,
            bd=1,
            relief=tk.GROOVE
        )
        frame.pack(fill=tk.X, padx=12, pady=6)
        return frame

    def _create_button(self, parent, text, command, variant="primary", width=20):
        palette = {
            "primary": (self.theme["primary"], "#ffffff"),
            "accent": (self.theme["accent"], "#ffffff"),
            "secondary": (self.theme["secondary"], "#ffffff"),
            "danger": (self.theme["danger"], "#ffffff")
        }
        bg_color, fg_color = palette.get(variant, palette["primary"])
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg_color,
            fg=fg_color,
            activebackground=bg_color,
            activeforeground=fg_color,
            font=("Arial", 10),
            width=width,
            bd=0,
            relief=tk.FLAT,
            highlightthickness=0,
            padx=4,
            pady=4
        )
    
    def setup_gui(self):
        """Create all GUI components"""
        
        # ============ LEFT PANEL - Original Image ============
        left_panel = tk.Frame(self.root, bg=self.theme["panel"], width=400, height=800, bd=0)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, padx=5, pady=5)
        
        tk.Label(
            left_panel,
            text="Original Image",
            font=("Arial", 14, "bold"),
            bg=self.theme["panel"],
            fg=self.theme["text"]
        ).pack(pady=5)
        
        self.original_canvas = tk.Canvas(left_panel, width=380, height=380, bg="white")
        self.original_canvas.pack(pady=10)
        
        # Button to load image
        load_btn = self._create_button(left_panel, "Choose Image", self.load_image, variant="primary", width=18)
        load_btn.pack(pady=10)
        
        # ============ CENTER PANEL - Controls ============
        center_panel = tk.Frame(self.root, bg=self.theme["panel"], width=500)
        center_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        notebook = ttk.Notebook(center_panel)
        notebook.pack(fill=tk.BOTH, expand=True)

        intensity_tab = self._build_tab(notebook, "Intensity & Histogram")
        self.create_intensity_controls(intensity_tab)
        self.create_histogram_controls(intensity_tab)

        spatial_tab = self._build_tab(notebook, "Spatial Filters")
        self.create_builtin_filter_controls(spatial_tab)

        custom_tab = self._build_tab(notebook, "Custom & Combining")
        self.create_custom_filter_controls(custom_tab)
        self.create_combining_controls(custom_tab)

        frequency_tab = self._build_tab(notebook, "Frequency Domain")
        self.create_frequency_controls(frequency_tab)
        
        # ============ RIGHT PANEL - Processed Image ============
        right_panel = tk.Frame(self.root, bg=self.theme["panel"], width=400, height=800, bd=0)
        right_panel.pack(side=tk.LEFT, fill=tk.BOTH, padx=5, pady=5)
        
        tk.Label(
            right_panel,
            text="Processed Image",
            font=("Arial", 14, "bold"),
            bg=self.theme["panel"],
            fg=self.theme["text"]
        ).pack(pady=5)
        
        self.processed_canvas = tk.Canvas(right_panel, width=380, height=380, bg="white")
        self.processed_canvas.pack(pady=10)
        
        # Action buttons
        button_frame = tk.Frame(right_panel, bg=self.theme["panel"])
        button_frame.pack(pady=10)
        
        self._create_button(button_frame, "View Histogram", self.show_histogram, variant="primary", width=18).pack(pady=5)
        self._create_button(button_frame, "Save Result", self.save_image, variant="secondary", width=18).pack(pady=5)
        self._create_button(button_frame, "Reset", self.reset_image, variant="danger", width=18).pack(pady=5)

    def _build_tab(self, notebook, title):
        """
            Chức năng: Tạo tab có vùng cuộn cho nhóm điều khiển.
            Nhận vào: notebook chứa các tab, tiêu đề tab.
            Trả về: Frame cuộn dùng để gắn các điều khiển con.
        """
        tab_container = tk.Frame(notebook, bg=self.theme["panel"])
        notebook.add(tab_container, text=title)

        canvas = tk.Canvas(tab_container, bg=self.theme["panel"], highlightthickness=0, bd=0)
        scrollbar = tk.Scrollbar(tab_container, orient="vertical", command=canvas.yview)
        inner_frame = tk.Frame(canvas, bg=self.theme["panel"])

        inner_frame.bind(
            "<Configure>",
            lambda event: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        canvas.create_window((0, 0), window=inner_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        return inner_frame
    
    def create_intensity_controls(self, parent):
        """Create intensity transformation controls"""
        
        negative_frame = self._create_section(parent, "Negative Image")
        self._create_button(negative_frame, "Apply Negative", self.apply_negative, width=22).pack(fill=tk.X)

        piecewise_frame = self._create_section(parent, "Piecewise-Linear")
        ttk.Label(piecewise_frame, text="Low Value:", foreground=self.theme["muted_text"], font=("Arial", 9)).pack(anchor="w")
        self.piecewise_low_slider = tk.Scale(
            piecewise_frame,
            from_=0,
            to=255,
            orient=tk.HORIZONTAL,
            length=300,
            bg=self.theme["panel"],
            highlightthickness=0
        )
        self.piecewise_low_slider.set(50)
        self.piecewise_low_slider.pack(pady=4)

        ttk.Label(piecewise_frame, text="High Value:", foreground=self.theme["muted_text"], font=("Arial", 9)).pack(anchor="w")
        self.piecewise_high_slider = tk.Scale(
            piecewise_frame,
            from_=0,
            to=255,
            orient=tk.HORIZONTAL,
            length=300,
            bg=self.theme["panel"],
            highlightthickness=0
        )
        self.piecewise_high_slider.set(200)
        self.piecewise_high_slider.pack(pady=4)

        self._create_button(piecewise_frame, "Apply Piecewise", self.apply_piecewise, width=22).pack(pady=4)

        log_frame = self._create_section(parent, "Logarithmic Transform")
        ttk.Label(log_frame, text="Constant C:", foreground=self.theme["muted_text"], font=("Arial", 9)).pack(anchor="w")
        self.log_c_slider = tk.Scale(
            log_frame,
            from_=1,
            to=100,
            orient=tk.HORIZONTAL,
            length=300,
            bg=self.theme["panel"],
            highlightthickness=0
        )
        self.log_c_slider.set(30)
        self.log_c_slider.pack(pady=4)

        self._create_button(log_frame, "Apply Logarithmic", self.apply_logarithmic, width=22).pack(pady=4)

        gamma_frame = self._create_section(parent, "Power-Law (Gamma)")
        ttk.Label(gamma_frame, text="Gamma Value:", foreground=self.theme["muted_text"], font=("Arial", 9)).pack(anchor="w")
        self.gamma_slider = tk.Scale(
            gamma_frame,
            from_=0.1,
            to=5.0,
            resolution=0.1,
            orient=tk.HORIZONTAL,
            length=300,
            bg=self.theme["panel"],
            highlightthickness=0
        )
        self.gamma_slider.set(1.5)
        self.gamma_slider.pack(pady=4)

        self._create_button(gamma_frame, "Apply Gamma", self.apply_gamma, width=22).pack(pady=4)
    
    def create_histogram_controls(self, parent):
        """Create histogram equalization controls"""
        
        histogram_frame = self._create_section(parent, "Histogram Equalization")
        self._create_button(
            histogram_frame,
            "Apply Histogram Equalization",
            self.apply_histogram_equalization,
            width=24
        ).pack(fill=tk.X)
    
    def create_builtin_filter_controls(self, parent):
        """Create built-in filter controls"""
        
        lowpass_frame = self._create_section(parent, "Low-Pass Filter (Smoothing)")
        ttk.Label(lowpass_frame, text="Kernel Size:", foreground=self.theme["muted_text"], font=("Arial", 9)).pack(anchor="w")
        self.lowpass_kernel_slider = tk.Scale(
            lowpass_frame,
            from_=3,
            to=15,
            resolution=2,
            orient=tk.HORIZONTAL,
            length=300,
            bg=self.theme["panel"],
            highlightthickness=0
        )
        self.lowpass_kernel_slider.set(5)
        self.lowpass_kernel_slider.pack(pady=4)
        self._create_button(lowpass_frame, "Apply Low-Pass Filter", self.apply_lowpass, width=22).pack(pady=4)

        highpass_frame = self._create_section(parent, "High-Pass Filter (Sharpening)")
        ttk.Label(highpass_frame, text="Sigma Value:", foreground=self.theme["muted_text"], font=("Arial", 9)).pack(anchor="w")
        self.highpass_sigma_slider = tk.Scale(
            highpass_frame,
            from_=1,
            to=10,
            resolution=0.5,
            orient=tk.HORIZONTAL,
            length=300,
            bg=self.theme["panel"],
            highlightthickness=0
        )
        self.highpass_sigma_slider.set(3)
        self.highpass_sigma_slider.pack(pady=4)
        self._create_button(highpass_frame, "Apply High-Pass Filter", self.apply_highpass, width=22).pack(pady=4)
    
    def create_custom_filter_controls(self, parent):
        """Create custom filter controls"""
        
        custom_frame = self._create_section(parent, "Custom Filters (Manual Implementation)")
        ttk.Label(custom_frame, text="Filter Kernel Size:", foreground=self.theme["muted_text"], font=("Arial", 9)).pack(anchor="w")
        self.custom_kernel_slider = tk.Scale(
            custom_frame,
            from_=3,
            to=9,
            resolution=2,
            orient=tk.HORIZONTAL,
            length=300,
            bg=self.theme["panel"],
            highlightthickness=0
        )
        self.custom_kernel_slider.set(3)
        self.custom_kernel_slider.pack(pady=4)

        filter_buttons_frame = tk.Frame(custom_frame, bg=self.theme["panel"])
        filter_buttons_frame.pack(pady=4)

        self._create_button(filter_buttons_frame, "Median Filter", self.apply_median_filter, width=16).grid(row=0, column=0, padx=4, pady=4)
        self._create_button(filter_buttons_frame, "Max Filter", self.apply_max_filter, width=16).grid(row=0, column=1, padx=4, pady=4)
        self._create_button(filter_buttons_frame, "Min Filter", self.apply_min_filter, width=16).grid(row=1, column=0, padx=4, pady=4)
        self._create_button(filter_buttons_frame, "Box Filter", self.apply_box_filter, width=16).grid(row=1, column=1, padx=4, pady=4)
        self._create_button(filter_buttons_frame, "Gaussian Filter", self.apply_gaussian_filter, width=20).grid(row=2, column=0, columnspan=2, padx=4, pady=4)

    def create_combining_controls(self, parent):
        combining_frame = self._create_section(parent, "Combining Spatial Enhancement")

        ttk.Label(combining_frame, text="Gamma Value:", foreground=self.theme["muted_text"], font=("Arial", 9)).pack(anchor="w")
        self.comb_gamma_slider = tk.Scale(
            combining_frame,
            from_=0.1,
            to=2.5,
            resolution=0.1,
            orient=tk.HORIZONTAL,
            length=300,
            bg=self.theme["panel"],
            highlightthickness=0
        )
        self.comb_gamma_slider.set(0.5)
        self.comb_gamma_slider.pack(pady=4)

        ttk.Label(combining_frame, text="Smoothing Kernel (odd):", foreground=self.theme["muted_text"], font=("Arial", 9)).pack(anchor="w")
        self.comb_kernel_slider = tk.Scale(
            combining_frame,
            from_=3,
            to=9,
            resolution=2,
            orient=tk.HORIZONTAL,
            length=300,
            bg=self.theme["panel"],
            highlightthickness=0
        )
        self.comb_kernel_slider.set(5)
        self.comb_kernel_slider.pack(pady=4)

        self._create_button(combining_frame, "Apply Combining Enhancer", self.apply_combining_enhancement, width=25).pack(pady=4)
        self._create_button(combining_frame, "Show Combining Steps", self.show_combining_steps, variant="secondary", width=25).pack(pady=2)

    def create_frequency_controls(self, parent):
        freq_frame = self._create_section(parent, "Frequency Domain & Comparison")

        ttk.Label(freq_frame, text="Mode (lowpass/highpass):", foreground=self.theme["muted_text"], font=("Arial", 9)).pack(anchor="w")
        self.freq_mode_var = tk.StringVar(value="lowpass")
        mode_menu = tk.OptionMenu(freq_frame, self.freq_mode_var, "lowpass", "highpass")
        mode_menu.config(width=15)
        mode_menu.pack(pady=2, anchor="w")

        ttk.Label(freq_frame, text="Frequency Filter Type:", foreground=self.theme["muted_text"], font=("Arial", 9)).pack(anchor="w")
        self.freq_filter_var = tk.StringVar(value="ideal")
        filter_menu = tk.OptionMenu(freq_frame, self.freq_filter_var,
                                    "ideal", "butterworth", "gaussian",
                                    "laplacian", "bandpass", "bandstop")
        filter_menu.config(width=20)
        filter_menu.pack(pady=2, anchor="w")

        ttk.Label(freq_frame, text="Cutoff Radius:", foreground=self.theme["muted_text"], font=("Arial", 9)).pack(anchor="w")
        self.freq_cutoff_slider = tk.Scale(freq_frame, from_=5, to=128, resolution=1,
                                           orient=tk.HORIZONTAL, length=300, bg=self.theme["panel"], highlightthickness=0)
        self.freq_cutoff_slider.set(40)
        self.freq_cutoff_slider.pack()

        ttk.Label(freq_frame, text="Band High (band filters):", foreground=self.theme["muted_text"], font=("Arial", 9)).pack(anchor="w")
        self.freq_band_slider = tk.Scale(freq_frame, from_=10, to=200, resolution=1,
                                         orient=tk.HORIZONTAL, length=300, bg=self.theme["panel"], highlightthickness=0)
        self.freq_band_slider.set(80)
        self.freq_band_slider.pack()

        ttk.Label(freq_frame, text="Butterworth Order:", foreground=self.theme["muted_text"], font=("Arial", 9)).pack(anchor="w")
        self.freq_order_slider = tk.Scale(freq_frame, from_=1, to=10, resolution=1,
                                          orient=tk.HORIZONTAL, length=300, bg=self.theme["panel"], highlightthickness=0)
        self.freq_order_slider.set(2)
        self.freq_order_slider.pack()

        ttk.Label(freq_frame, text="Spatial Kernel (smoothing):", foreground=self.theme["muted_text"], font=("Arial", 9)).pack(anchor="w")
        self.freq_spatial_kernel_slider = tk.Scale(freq_frame, from_=3, to=15, resolution=2,
                                                   orient=tk.HORIZONTAL, length=300, bg=self.theme["panel"], highlightthickness=0)
        self.freq_spatial_kernel_slider.set(5)
        self.freq_spatial_kernel_slider.pack()

        ttk.Label(freq_frame, text="Spatial Sigma (sharpening):", foreground=self.theme["muted_text"], font=("Arial", 9)).pack(anchor="w")
        self.freq_spatial_sigma_slider = tk.Scale(freq_frame, from_=0.5, to=5.0, resolution=0.1,
                                                  orient=tk.HORIZONTAL, length=300, bg=self.theme["panel"], highlightthickness=0)
        self.freq_spatial_sigma_slider.set(1.5)
        self.freq_spatial_sigma_slider.pack()

        self._create_button(freq_frame, "Apply Frequency Filter", self.apply_frequency_filter_ui, width=25).pack(pady=4)
        self._create_button(freq_frame, "Compare Spatial vs Frequency", self.run_frequency_comparison, variant="accent", width=25).pack(pady=2)
        self._create_button(freq_frame, "Show Frequency Spectrum", self.show_frequency_spectrum, variant="secondary", width=25).pack(pady=2)

        ttk.Label(freq_frame, textvariable=self.comparison_summary_var, foreground=self.theme["muted_text"], wraplength=360, justify=tk.LEFT).pack(pady=4, anchor="w")
    
    # ============ IMAGE OPERATIONS ============
    
    def load_image(self):
        """Load an image file from disk"""
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp *.tiff"), ("All Files", "*.*")]
        )

        if not file_path:
            if DEFAULT_IMAGE_PATH.exists():
                messagebox.showinfo("Info", "No image selected. Loaded sample.jpg automatically.")
                self._load_image_from_path(str(DEFAULT_IMAGE_PATH))
            else:
                messagebox.showerror(
                    "Error",
                    f"No image selected and default sample missing:\n{DEFAULT_IMAGE_PATH}"
                )
            return

        self._load_image_from_path(file_path)

    def _load_image_from_path(self, file_path, notify_success=True):
        """
            Chức năng:
            Nhận vào:
            Trả về:
        """
        self.original_img = cv2.imread(file_path)

        if self.original_img is None:
            messagebox.showerror("Error", f"Cannot load the selected image at:\n{file_path}")
            return False

        self.combining_steps = None
        self.frequency_spectrum = None
        self.comparison_summary_var.set("Run comparison to view stats.")
        img_rgb = cv2.cvtColor(self.original_img, cv2.COLOR_BGR2RGB)
        display_image(img_rgb, self.original_canvas)

        if notify_success:
            messagebox.showinfo("Success", "Image loaded successfully!")
        return True

    def load_default_image(self):
        """
            Chức năng:
            Nhận vào:
            Trả về:
        """
        if not DEFAULT_IMAGE_PATH.exists():
            messagebox.showwarning(
                "Warning",
                f"Default image not found at:\n{DEFAULT_IMAGE_PATH}\nPlease load an image manually."
            )
            return
        self._load_image_from_path(str(DEFAULT_IMAGE_PATH), notify_success=False)
    
    def save_image(self):
        """Save the processed image to disk"""
        if self.processed_img is None:
            messagebox.showwarning("Warning", "No processed image to save!")
            return
        
        file_path = filedialog.asksaveasfilename(
            title="Save Image",
            defaultextension=".png",
            filetypes=[("PNG Files", "*.png"), ("JPEG Files", "*.jpg"), ("All Files", "*.*")]
        )
        
        if file_path:
            cv2.imwrite(file_path, self.processed_img)
            messagebox.showinfo("Success", f"Image saved successfully to:\n{file_path}")
    
    def reset_image(self):
        """Reset to original image"""
        if self.original_img is None:
            messagebox.showwarning("Warning", "No image loaded!")
            return
        
        self.processed_canvas.delete("all")
        self.processed_img = None
        self.combining_steps = None
        self.frequency_spectrum = None
        self.comparison_summary_var.set("Run comparison to view stats.")
        messagebox.showinfo("Reset", "Processed image cleared!")
    
    # ============ INTENSITY TRANSFORMATIONS ============
    
    def apply_negative(self):
        """Apply negative transformation"""
        if self.original_img is None:
            messagebox.showwarning("Warning", "Please load an image first!")
            return
        
        self.processed_img = apply_negative_transform(self.original_img)
        img_rgb = cv2.cvtColor(self.processed_img, cv2.COLOR_BGR2RGB)
        display_image(img_rgb, self.processed_canvas)
        messagebox.showinfo("Applied", "Negative transformation applied!")
    
    def apply_piecewise(self):
        """Apply piecewise-linear transformation"""
        if self.original_img is None:
            messagebox.showwarning("Warning", "Please load an image first!")
            return
        
        low_val = self.piecewise_low_slider.get()
        high_val = self.piecewise_high_slider.get()
        
        if low_val >= high_val:
            messagebox.showwarning("Warning", "Low value must be less than High value!")
            return
        
        self.processed_img = apply_piecewise_linear(self.original_img, low_val, high_val)
        img_rgb = cv2.cvtColor(self.processed_img, cv2.COLOR_BGR2RGB)
        display_image(img_rgb, self.processed_canvas)
        messagebox.showinfo("Applied", "Piecewise-linear transformation applied!")
    
    def apply_logarithmic(self):
        """Apply logarithmic transformation"""
        if self.original_img is None:
            messagebox.showwarning("Warning", "Please load an image first!")
            return
        
        c_value = self.log_c_slider.get()
        self.processed_img = apply_logarithmic_transform(self.original_img, c_value)
        img_rgb = cv2.cvtColor(self.processed_img, cv2.COLOR_BGR2RGB)
        display_image(img_rgb, self.processed_canvas)
        messagebox.showinfo("Applied", "Logarithmic transformation applied!")
    
    def apply_gamma(self):
        """Apply power-law (gamma) transformation"""
        if self.original_img is None:
            messagebox.showwarning("Warning", "Please load an image first!")
            return
        
        gamma_val = self.gamma_slider.get()
        self.processed_img = apply_gamma_transform(self.original_img, gamma_val)
        img_rgb = cv2.cvtColor(self.processed_img, cv2.COLOR_BGR2RGB)
        display_image(img_rgb, self.processed_canvas)
        messagebox.showinfo("Applied", f"Gamma transformation applied with γ={gamma_val}!")
    
    # ============ HISTOGRAM EQUALIZATION ============
    
    def apply_histogram_equalization(self):
        """Apply histogram equalization"""
        if self.original_img is None:
            messagebox.showwarning("Warning", "Please load an image first!")
            return
        
        self.processed_img = apply_histogram_equalization(self.original_img)
        img_rgb = cv2.cvtColor(self.processed_img, cv2.COLOR_BGR2RGB)
        display_image(img_rgb, self.processed_canvas)
        messagebox.showinfo("Applied", "Histogram equalization applied!")
    
    # ============ BUILT-IN FILTERS ============
    
    def apply_lowpass(self):
        """Apply low-pass filter using cv2"""
        if self.original_img is None:
            messagebox.showwarning("Warning", "Please load an image first!")
            return
        
        kernel_size = int(self.lowpass_kernel_slider.get())
        if kernel_size % 2 == 0:
            kernel_size += 1
        
        self.processed_img = cv2.blur(self.original_img, (kernel_size, kernel_size))
        img_rgb = cv2.cvtColor(self.processed_img, cv2.COLOR_BGR2RGB)
        display_image(img_rgb, self.processed_canvas)
        messagebox.showinfo("Applied", f"Low-pass filter applied with kernel {kernel_size}x{kernel_size}!")
    
    def apply_highpass(self):
        """Apply high-pass filter using cv2"""
        if self.original_img is None:
            messagebox.showwarning("Warning", "Please load an image first!")
            return
        
        sigma_val = self.highpass_sigma_slider.get()
        blurred = cv2.GaussianBlur(self.original_img, (0, 0), sigma_val)
        sharpened = cv2.addWeighted(self.original_img, 2.0, blurred, -1.0, 0)
        self.processed_img = np.clip(sharpened, 0, 255).astype(np.uint8)
        
        img_rgb = cv2.cvtColor(self.processed_img, cv2.COLOR_BGR2RGB)
        display_image(img_rgb, self.processed_canvas)
        messagebox.showinfo("Applied", f"High-pass filter applied with sigma={sigma_val}!")
    
    # ============ CUSTOM FILTERS ============
    
    def apply_median_filter(self):
        """Apply custom median filter"""
        if self.original_img is None:
            messagebox.showwarning("Warning", "Please load an image first!")
            return
        
        kernel_size = int(self.custom_kernel_slider.get())
        self.processed_img = apply_median_filter(self.original_img, kernel_size)
        
        img_rgb = cv2.cvtColor(self.processed_img, cv2.COLOR_BGR2RGB)
        display_image(img_rgb, self.processed_canvas)
        messagebox.showinfo("Applied", f"Median filter applied with {kernel_size}x{kernel_size} kernel!")
    
    def apply_max_filter(self):
        """Apply custom max filter"""
        if self.original_img is None:
            messagebox.showwarning("Warning", "Please load an image first!")
            return
        
        kernel_size = int(self.custom_kernel_slider.get())
        self.processed_img = apply_max_filter(self.original_img, kernel_size)
        
        img_rgb = cv2.cvtColor(self.processed_img, cv2.COLOR_BGR2RGB)
        display_image(img_rgb, self.processed_canvas)
        messagebox.showinfo("Applied", f"Max filter applied with {kernel_size}x{kernel_size} kernel!")
    
    def apply_min_filter(self):
        """Apply custom min filter"""
        if self.original_img is None:
            messagebox.showwarning("Warning", "Please load an image first!")
            return
        
        kernel_size = int(self.custom_kernel_slider.get())
        self.processed_img = apply_min_filter(self.original_img, kernel_size)
        
        img_rgb = cv2.cvtColor(self.processed_img, cv2.COLOR_BGR2RGB)
        display_image(img_rgb, self.processed_canvas)
        messagebox.showinfo("Applied", f"Min filter applied with {kernel_size}x{kernel_size} kernel!")
    
    def apply_box_filter(self):
        """Apply custom box filter"""
        if self.original_img is None:
            messagebox.showwarning("Warning", "Please load an image first!")
            return
        
        kernel_size = int(self.custom_kernel_slider.get())
        self.processed_img = apply_box_filter(self.original_img, kernel_size)
        
        img_rgb = cv2.cvtColor(self.processed_img, cv2.COLOR_BGR2RGB)
        display_image(img_rgb, self.processed_canvas)
        messagebox.showinfo("Applied", f"Box filter applied with {kernel_size}x{kernel_size} kernel!")
    
    def apply_gaussian_filter(self):
        """Apply custom Gaussian filter"""
        if self.original_img is None:
            messagebox.showwarning("Warning", "Please load an image first!")
            return
        
        kernel_size = int(self.custom_kernel_slider.get())
        self.processed_img, sigma = apply_gaussian_filter(self.original_img, kernel_size)
        
        img_rgb = cv2.cvtColor(self.processed_img, cv2.COLOR_BGR2RGB)
        display_image(img_rgb, self.processed_canvas)
        messagebox.showinfo("Applied", f"Gaussian filter applied with {kernel_size}x{kernel_size} kernel (σ={sigma:.2f})!")

    def apply_combining_enhancement(self):
        if self.original_img is None:
            messagebox.showwarning("Warning", "Please load an image first!")
            return

        kernel_size = int(self.comb_kernel_slider.get())
        gamma_value = float(self.comb_gamma_slider.get())
        self.processed_img, self.combining_steps = run_combining_enhancement(
            self.original_img,
            kernel_size=kernel_size,
            gamma_value=gamma_value
        )

        img_rgb = cv2.cvtColor(self.processed_img, cv2.COLOR_BGR2RGB)
        display_image(img_rgb, self.processed_canvas)
        messagebox.showinfo("Applied", f"Combining enhancement applied (k={kernel_size}, γ={gamma_value:.2f})!")

    def build_frequency_mask_from_ui(self):
        if self.original_img is None:
            messagebox.showwarning("Warning", "Please load an image first!")
            return None

        mode = self.freq_mode_var.get().lower()
        filter_kind = self.freq_filter_var.get().lower()
        cutoff = int(self.freq_cutoff_slider.get())
        order = int(self.freq_order_slider.get())
        band_high = int(self.freq_band_slider.get())
        shape = self.original_img.shape[:2]

        if mode == "lowpass":
            if filter_kind not in {"ideal", "butterworth", "gaussian"}:
                messagebox.showwarning("Warning", "Low-pass mode supports Ideal/Butterworth/Gaussian only.")
                return None
            try:
                return build_lowpass_mask(shape, filter_kind, cutoff, order)
            except ValueError as error:
                messagebox.showerror("Error", str(error))
                return None

        band = None
        if filter_kind in {"bandpass", "bandstop"}:
            low = min(cutoff, band_high)
            high = max(cutoff + 1, band_high)
            band = (low, high)

        try:
            return build_highpass_mask(shape, filter_kind, cutoff, order, band=band)
        except ValueError as error:
            messagebox.showerror("Error", str(error))
            return None

    def apply_frequency_filter_ui(self):
        mask = self.build_frequency_mask_from_ui()
        if mask is None:
            return

        result, spectrum, elapsed = apply_frequency_filter_with_runtime(self.original_img, mask)
        self.processed_img = result
        self.frequency_spectrum = spectrum
        img_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
        display_image(img_rgb, self.processed_canvas)
        messagebox.showinfo("Applied", f"Frequency filter applied in {elapsed:.2f} ms!")

    def run_frequency_comparison(self):
        if self.original_img is None:
            messagebox.showwarning("Warning", "Please load an image first!")
            return

        mode = self.freq_mode_var.get().lower()
        filter_kind = self.freq_filter_var.get().lower()
        cutoff = int(self.freq_cutoff_slider.get())
        order = int(self.freq_order_slider.get())
        band_high = int(self.freq_band_slider.get())

        if mode == "lowpass":
            if filter_kind not in {"ideal", "butterworth", "gaussian"}:
                messagebox.showwarning("Warning", "Low-pass comparison supports Ideal/Butterworth/Gaussian only.")
                return
            kernel_size = int(self.freq_spatial_kernel_slider.get())
            comparison = compare_lowpass_methods(self.original_img, kernel_size, filter_kind, cutoff, order)
        else:
            sigma = float(self.freq_spatial_sigma_slider.get())
            band = None
            if filter_kind in {"bandpass", "bandstop"}:
                low = min(cutoff, band_high)
                high = max(cutoff + 1, band_high)
                band = (low, high)
            comparison = compare_highpass_methods(self.original_img, sigma, filter_kind, cutoff, order, band)

        self.processed_img = comparison['frequency_image']
        self.frequency_spectrum = comparison['spectrum']
        img_rgb = cv2.cvtColor(self.processed_img, cv2.COLOR_BGR2RGB)
        display_image(img_rgb, self.processed_canvas)
        self.update_comparison_summary(comparison)
        messagebox.showinfo("Comparison", "Finished comparing spatial vs frequency filters.")

    def update_comparison_summary(self, comparison):
        metrics = comparison['metrics']
        summary_text = (
            f"Spatial: {comparison['spatial_time_ms']:.2f} ms | "
            f"PSNR={metrics['spatial_psnr']:.2f} dB | SSIM={metrics['spatial_ssim']:.3f}\n"
            f"Frequency: {comparison['frequency_time_ms']:.2f} ms | "
            f"PSNR={metrics['freq_psnr']:.2f} dB | SSIM={metrics['freq_ssim']:.3f}"
        )
        self.comparison_summary_var.set(summary_text)

    def show_frequency_spectrum(self):
        if self.frequency_spectrum is None:
            messagebox.showinfo("Info", "Run a frequency filter first to view its spectrum.")
            return

        window = tk.Toplevel(self.root)
        window.title("Frequency Spectrum")
        window.geometry("700x500")

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.imshow(self.frequency_spectrum, cmap='gray')
        ax.set_title('Filtered Spectrum')
        ax.axis('off')

        plt.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=window)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    # ============ HISTOGRAM DISPLAY ============
    
    def show_histogram(self):
        """Display histogram comparison in a new window"""
        if self.original_img is None:
            messagebox.showwarning("Warning", "Please load an image first!")
            return
        
        hist_window = tk.Toplevel(self.root)
        hist_window.title("Histogram Comparison")
        hist_window.geometry("900x500")
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Original image histogram
        img_gray_orig = cv2.cvtColor(self.original_img, cv2.COLOR_BGR2GRAY)
        axes[0].hist(img_gray_orig.ravel(), bins=256, range=[0, 256], color='blue', alpha=0.7)
        axes[0].set_title('Original Image Histogram', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('Pixel Intensity')
        axes[0].set_ylabel('Frequency')
        axes[0].grid(True, alpha=0.3)
        
        # Processed image histogram
        if self.processed_img is not None:
            img_gray_proc = cv2.cvtColor(self.processed_img, cv2.COLOR_BGR2GRAY)
            axes[1].hist(img_gray_proc.ravel(), bins=256, range=[0, 256], color='red', alpha=0.7)
            axes[1].set_title('Processed Image Histogram', fontsize=12, fontweight='bold')
        else:
            axes[1].set_title('No Processed Image', fontsize=12, fontweight='bold')
        
        axes[1].set_xlabel('Pixel Intensity')
        axes[1].set_ylabel('Frequency')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, master=hist_window)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def show_combining_steps(self):
        if self.combining_steps is None:
            messagebox.showinfo("Info", "Please run the combining enhancement first.")
            return

        step_window = tk.Toplevel(self.root)
        step_window.title("Combining Spatial Enhancement Steps")
        step_window.geometry("1100x600")

        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        titles = {
            'a': '(a) Original Gray',
            'b': '(b) Laplacian',
            'c': '(c) a + b',
            'd': '(d) Sobel Gradient',
            'e': '(e) Smoothed Sobel',
            'f': '(f) Mask',
            'g': '(g) a + f',
            'h': '(h) Power-Law'
        }

        for ax, key in zip(axes.ravel(), ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h']):
            ax.imshow(self.combining_steps[key], cmap='gray', vmin=0, vmax=255)
            ax.set_title(titles[key])
            ax.axis('off')

        plt.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=step_window)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
