# Neural-style-transfer
import tkinter as tk
from tkinter import messagebox, filedialog
from PIL import Image, ImageTk, ImageFilter, ImageEnhance
import requests
from io import BytesIO
import numpy as np
import threading
from pathlib import Path

# Sample Images (Auto Download)
content_url = "https://pytorch.org/tutorials/_static/img/neural-style/picasso.jpg"
style_url = "https://pytorch.org/tutorials/_static/img/neural-style/dancing.jpg"

def load_image(url_or_path, max_size=200):
    """Load image from URL or file path"""
    try:
        if url_or_path.startswith('http'):
            response = requests.get(url_or_path, timeout=10)
            image = Image.open(BytesIO(response.content)).convert("RGB")
        else:
            image = Image.open(url_or_path).convert("RGB")
        
        # Resize to max_size
        image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        return image
    except Exception as e:
        print(f"Error loading image: {e}")
        return None

def extract_color_palette(image, num_colors=16):
    """Extract dominant colors from image"""
    img_small = image.resize((50, 50))
    img_array = np.array(img_small)
    pixels = img_array.reshape(-1, 3)
    
    # Get mean colors
    mean_color = pixels.mean(axis=0)
    std_color = pixels.std(axis=0)
    
    return mean_color, std_color

def apply_style_transfer(content_img, style_img, intensity=0.7):
    """Apply style transfer by color matching and filtering"""
    try:
        # Get style properties
        style_mean, style_std = extract_color_palette(style_img)
        content_mean, content_std = extract_color_palette(content_img)
        
        # Convert to numpy
        content_array = np.array(content_img, dtype=np.float32)
        
        # Normalize content
        content_normalized = (content_array - content_mean) / (content_std + 1e-6)
        
        # Apply style colors
        output = content_normalized * style_std + style_mean
        output = np.clip(output, 0, 255).astype(np.uint8)
        
        # Create output image
        output_img = Image.fromarray(output)
        
        # Apply filters for artistic effect
        output_img = output_img.filter(ImageFilter.SMOOTH)
        output_img = output_img.filter(ImageFilter.EDGE_ENHANCE)
        
        # Blend with original
        blended = Image.blend(content_img, output_img, intensity)
        
        return blended
    except Exception as e:
        print(f"Error in style transfer: {e}")
        return content_img

class NeuralStyleTransferGUI:
    """GUI for Neural Style Transfer"""
    def __init__(self, root):
        self.root = root
        self.root.title("Neural Style Transfer GUI")
        self.root.geometry("900x700")
        self.root.config(bg="#f0f0f0")
        
        self.content_image = None
        self.style_image = None
        self.output_image = None
        
        self.setup_ui()
        self.load_defaults()
    
    def setup_ui(self):
        """Setup the GUI layout"""
        # Title
        title = tk.Label(self.root, text="Neural Style Transfer", 
                        font=("Arial", 24, "bold"), bg="#f0f0f0")
        title.pack(pady=10)
        
        # Frame for buttons
        button_frame = tk.Frame(self.root, bg="#f0f0f0")
        button_frame.pack(pady=10)
        
        tk.Button(button_frame, text="Load Content Image", command=self.load_content,
                 width=20, bg="#4CAF50", fg="white", font=("Arial", 10)).grid(row=0, column=0, padx=5)
        tk.Button(button_frame, text="Load Style Image", command=self.load_style,
                 width=20, bg="#2196F3", fg="white", font=("Arial", 10)).grid(row=0, column=1, padx=5)
        tk.Button(button_frame, text="Use Default Images", command=self.load_defaults,
                 width=20, bg="#FF9800", fg="white", font=("Arial", 10)).grid(row=0, column=2, padx=5)
        
        # Frame for images display
        images_frame = tk.Frame(self.root, bg="#f0f0f0")
        images_frame.pack(pady=10, fill=tk.BOTH, expand=True)
        
        # Content image
        self.content_label = tk.Label(images_frame, text="Content Image", 
                                     bg="white", width=25, height=15, font=("Arial", 10))
        self.content_label.pack(side=tk.LEFT, padx=5, fill=tk.BOTH, expand=True)
        
        # Style image
        self.style_label = tk.Label(images_frame, text="Style Image", 
                                   bg="white", width=25, height=15, font=("Arial", 10))
        self.style_label.pack(side=tk.LEFT, padx=5, fill=tk.BOTH, expand=True)
        
        # Output image
        self.output_label = tk.Label(images_frame, text="Output Image", 
                                    bg="white", width=25, height=15, font=("Arial", 10))
        self.output_label.pack(side=tk.LEFT, padx=5, fill=tk.BOTH, expand=True)
        
        # Control frame
        control_frame = tk.Frame(self.root, bg="#f0f0f0")
        control_frame.pack(pady=10)
        
        # Intensity slider
        tk.Label(control_frame, text="Intensity:", bg="#f0f0f0", font=("Arial", 10)).pack(side=tk.LEFT, padx=5)
        self.intensity_var = tk.DoubleVar(value=0.7)
        intensity_scale = tk.Scale(control_frame, from_=0.1, to=1.0, orient=tk.HORIZONTAL,
                                   variable=self.intensity_var, resolution=0.1,
                                   bg="#f0f0f0", fg="black")
        intensity_scale.pack(side=tk.LEFT, padx=5)
        
        # Transfer button
        tk.Button(self.root, text="Transfer Style", command=self.transfer_style,
                 width=30, bg="#9C27B0", fg="white", font=("Arial", 12, "bold")).pack(pady=10)
        
        # Status label
        self.status_label = tk.Label(self.root, text="Ready", 
                                    bg="#f0f0f0", font=("Arial", 10), fg="#666")
        self.status_label.pack()
    
    def load_content(self):
        """Load content image from file"""
        file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")])
        if file_path:
            self.content_image = load_image(file_path)
            if self.content_image is not None:
                self.display_image(self.content_label, self.content_image)
                self.status_label.config(text="Content image loaded")
    
    def load_style(self):
        """Load style image from file"""
        file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")])
        if file_path:
            self.style_image = load_image(file_path)
            if self.style_image is not None:
                self.display_image(self.style_label, self.style_image)
                self.status_label.config(text="Style image loaded")
    
    def load_defaults(self):
        """Load default images from URLs"""
        self.status_label.config(text="Loading default images...")
        self.root.update()
        
        self.content_image = load_image(content_url)
        self.style_image = load_image(style_url)
        
        if self.content_image is not None:
            self.display_image(self.content_label, self.content_image)
        if self.style_image is not None:
            self.display_image(self.style_label, self.style_image)
        
        self.status_label.config(text="Default images loaded")
    
    def display_image(self, label, image, max_size=200):
        """Display image on label"""
        try:
            img = image.copy()
            img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(img)
            label.config(image=photo, text="")
            label.image = photo
        except Exception as e:
            label.config(text=f"Error: {e}")
    
    def transfer_style(self):
        """Transfer style to content image"""
        if self.content_image is None or self.style_image is None:
            messagebox.showerror("Error", "Please load both content and style images")
            return
        
        self.status_label.config(text="Transferring style... (this may take a few seconds)")
        self.root.update()
        
        try:
            # Run style transfer in background thread
            thread = threading.Thread(target=self._transfer_thread)
            thread.daemon = True
            thread.start()
        except Exception as e:
            messagebox.showerror("Error", f"Error during transfer: {e}")
            self.status_label.config(text="Ready")
    
    def _transfer_thread(self):
        """Run style transfer in separate thread"""
        try:
            intensity = self.intensity_var.get()
            output = apply_style_transfer(
                self.content_image,
                self.style_image,
                intensity=intensity
            )
            self.output_image = output
            
            # Update GUI in main thread
            self.root.after(0, self._display_output)
        except Exception as e:
            print(f"Transfer error: {e}")
            self.root.after(0, lambda: messagebox.showerror("Error", f"Error during transfer: {e}"))
            self.root.after(0, lambda: self.status_label.config(text="Ready"))
    
    def _display_output(self):
        """Display output image (called from main thread)"""
        if self.output_image is not None:
            self.display_image(self.output_label, self.output_image)
            self.status_label.config(text="Style transfer completed!")

if __name__ == "__main__":
    root = tk.Tk()
    app = NeuralStyleTransferGUI(root)
    root.mainloop()
