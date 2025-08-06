import os
import sys
import tkinter as tk
from tkinter import messagebox, ttk
import subprocess
from PIL import Image, ImageTk
import threading

class SignLanguageTranslatorLauncher:
    def __init__(self, root):
        self.root = root
        self.root.title("Sign Language Translator")
        self.root.geometry("600x500")
        self.root.minsize(500, 400)  # Set minimum size for responsiveness
        self.root.resizable(True, True)  # Allow resizing for better responsiveness
        
        # Set app icon if available
        try:
            self.root.iconbitmap("icon.ico")
        except:
            pass
            
        # Configure style
        self.style = ttk.Style()
        self.style.configure('TFrame', background='#f0f0f0')
        self.style.configure('TButton', font=('Arial', 10), background='#4a86e8')
        self.style.configure('TLabel', font=('Arial', 10), background='#f0f0f0')
        self.style.configure('Header.TLabel', font=('Arial', 16, 'bold'), background='#f0f0f0')
        self.style.configure('Subheader.TLabel', font=('Arial', 11), background='#f0f0f0')
        self.style.configure('Status.TLabelframe', background='#f0f0f0')
        
        # Create a loading indicator variable
        self.loading = tk.BooleanVar(value=False)
        self.status_message = tk.StringVar(value="Ready")
        
        # Create a progress bar for visual feedback
        self.progress = ttk.Progressbar(root, orient="horizontal", length=200, mode="indeterminate")
        self.progress.pack(side=tk.BOTTOM, fill=tk.X, padx=20, pady=10)
        self.progress.pack_forget()  # Hide initially
        
        # Create main frame with responsive padding
        main_frame = ttk.Frame(root, padding="20", style='TFrame')
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Make the main frame grid responsive
        main_frame.columnconfigure(0, weight=1)
        
        # Title label with improved styling
        title_label = ttk.Label(main_frame, text="Sign Language to Text Translator", 
                               style='Header.TLabel')
        title_label.pack(pady=10)
        
        # Description with responsive wrapping
        desc_text = "Translate American Sign Language (ASL) to text in real-time using your webcam."
        desc_label = ttk.Label(main_frame, text=desc_text, wraplength=500, style='Subheader.TLabel')
        desc_label.pack(pady=10)
        
        # Status message display
        status_message_label = ttk.Label(main_frame, textvariable=self.status_message, 
                                       foreground='#4a86e8', font=("Arial", 10, "italic"))
        status_message_label.pack(pady=5)
        
        # Buttons frame with responsive layout
        button_frame = ttk.Frame(main_frame, style='TFrame')
        button_frame.pack(pady=20, fill=tk.X)
        
        # Configure button frame for responsiveness
        for i in range(2):
            button_frame.columnconfigure(i, weight=1)
        for i in range(3):
            button_frame.rowconfigure(i, weight=1)
        
        # Create buttons
        self.create_button(button_frame, "Start Translator", self.start_translator, 0, 0)
        self.create_button(button_frame, "Start MNIST Translator", self.start_mnist_translator, 0, 1)
        self.create_button(button_frame, "Collect Training Data", self.collect_data, 1, 0)
        self.create_button(button_frame, "Train Model", self.train_model, 1, 1)
        self.create_button(button_frame, "Train with MNIST", self.train_mnist, 2, 0)
        self.create_button(button_frame, "Run Tests", self.run_tests, 2, 1)
        
        # Status frame
        status_frame = ttk.LabelFrame(main_frame, text="Status", padding="10")
        status_frame.pack(fill=tk.X, pady=10)
        
        # Check dependencies
        self.status_label = ttk.Label(status_frame, text="Checking dependencies...")
        self.status_label.pack(anchor=tk.W)
        
        # Check for model file
        self.model_label = ttk.Label(status_frame, text="")
        self.model_label.pack(anchor=tk.W)
        
        # Check for dataset
        self.dataset_label = ttk.Label(status_frame, text="")
        self.dataset_label.pack(anchor=tk.W)
        
        # Footer
        footer_label = ttk.Label(main_frame, text="Press ESC to exit any application window")
        footer_label.pack(side=tk.BOTTOM, pady=10)
        
        # Run initial checks
        self.root.after(100, self.check_status)
    
    def create_button(self, parent, text, command, row, col):
        # Create a custom styled button with hover effect
        button_style = f'Button{row}{col}.TButton'
        self.style.configure(button_style, font=('Arial', 10), padding=10)
        
        # Create the button with the custom style
        button = ttk.Button(parent, text=text, command=lambda: self.run_with_feedback(command), style=button_style, width=20)
        button.grid(row=row, column=col, padx=10, pady=10, sticky='ew')  # Make buttons expand with window
        
        # Add hover effect
        button.bind('<Enter>', lambda e, b=button_style: self.style.configure(b, background='#3a76d8'))
        button.bind('<Leave>', lambda e, b=button_style: self.style.configure(b, background='#4a86e8'))
        
        return button
    
    def check_status(self):
        # Check dependencies
        try:
            import cv2
            import mediapipe
            import tensorflow
            self.status_label.config(text="✓ All dependencies installed")
        except ImportError as e:
            self.status_label.config(text=f"✗ Missing dependency: {str(e)}")
        
        # Check for model file
        if os.path.exists("model.h5"):
            self.model_label.config(text="✓ Model file found")
        else:
            self.model_label.config(text="✗ Model file not found. Train the model first.")
        
        # Check for dataset
        if os.path.exists("dataset") and os.path.exists("dataset/labels.json"):
            self.dataset_label.config(text="✓ Dataset found")
        else:
            self.dataset_label.config(text="✗ Dataset not found. Collect data first.")
    
    def run_with_feedback(self, command):
        """Run a command with visual feedback"""
        # Show loading indicators
        self.loading.set(True)
        self.progress.pack(side=tk.BOTTOM, fill=tk.X, padx=20, pady=10)
        self.progress.start()
        self.status_message.set(f"Starting process...")
        
        # Run the command in a separate thread to keep UI responsive
        threading.Thread(target=self._run_command_thread, args=(command,), daemon=True).start()
    
    def _run_command_thread(self, command):
        """Execute the command in a background thread"""
        try:
            command()
            # Update UI from the main thread
            self.root.after(0, self._finish_command, True, "Process started successfully")
        except Exception as e:
            # Update UI from the main thread
            self.root.after(0, self._finish_command, False, str(e))
    
    def _finish_command(self, success, message):
        """Update UI after command completion"""
        self.loading.set(False)
        self.progress.stop()
        self.progress.pack_forget()
        
        if success:
            self.status_message.set(message)
        else:
            self.status_message.set(f"Error: {message}")
            messagebox.showerror("Error", f"Operation failed: {message}")
    
    def run_python_script(self, script_name):
        """Run a Python script with proper error handling"""
        try:
            self.status_message.set(f"Starting {script_name}...")
            subprocess.Popen([sys.executable, script_name])
            return True
        except Exception as e:
            self.status_message.set(f"Failed to run {script_name}")
            messagebox.showerror("Error", f"Failed to run {script_name}: {str(e)}")
            return False
    
    def start_translator(self):
        self.run_python_script("app.py")
    
    def start_mnist_translator(self):
        self.run_python_script("app_mnist.py")
    
    def collect_data(self):
        self.run_python_script("data_collection.py")
    
    def train_model(self):
        self.run_python_script("train.py")
    
    def train_mnist(self):
        self.run_python_script("train_mnist.py")
    
    def run_tests(self):
        self.run_python_script("test.py")

def main():
    root = tk.Tk()
    app = SignLanguageTranslatorLauncher(root)
    root.mainloop()

if __name__ == "__main__":
    main()