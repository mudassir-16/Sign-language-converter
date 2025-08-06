import cv2
import numpy as np
import tensorflow as tf
import pyttsx3
import os
import time
from collections import deque

class MNISTSignLanguageTranslator:
    def __init__(self, model_path='mnist_model.h5', use_tts=False):
        print("Initializing MNIST Sign Language Translator...")
        
        # Load model with progress feedback
        if model_path and os.path.exists(model_path):
            print(f"Loading model from {model_path}...")
            try:
                self.model = tf.keras.models.load_model(model_path)
                print(f"✓ Model loaded successfully from {model_path}")
            except Exception as e:
                print(f"✗ Error loading model: {str(e)}")
                raise
        else:
            print(f"✗ Model file {model_path} not found. Please train the model first.")
            raise FileNotFoundError(f"Model file {model_path} not found")
        
        # Initialize text-to-speech engine if enabled
        self.use_tts = use_tts
        if self.use_tts:
            print("Initializing text-to-speech engine...")
            try:
                self.tts_engine = pyttsx3.init()
                self.tts_engine.setProperty('rate', 150)
                print("✓ Text-to-speech engine initialized")
            except Exception as e:
                print(f"✗ Error initializing text-to-speech: {str(e)}")
                self.use_tts = False
        
        # Map indices to ASL letters (excluding J which requires motion)
        self.label_map = {
            0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F', 6: 'G', 7: 'H', 8: 'I',
            9: 'K', 10: 'L', 11: 'M', 12: 'N', 13: 'O', 14: 'P', 15: 'Q', 16: 'R',
            17: 'S', 18: 'T', 19: 'U', 20: 'V', 21: 'W', 22: 'X', 23: 'Y', 24: 'Z'
        }
        
        # For smoothing predictions
        self.prediction_history = deque(maxlen=10)
        self.last_prediction = ""
        self.last_spoken_time = time.time()
        self.current_sentence = []
        self.space_added = False
        
        # UI settings
        self.window_name = "ASL Sign Language Translator"
        
        # ROI settings - make it adaptive to screen size
        self.roi_size = 28  # MNIST images are 28x28
        self.roi_width, self.roi_height = 200, 200
        self.roi_x, self.roi_y = None, None  # Will be set dynamically based on frame size
        self.roi_position_set = False
        
        # Colors for UI elements - modern color scheme
        self.colors = {
            'primary': (66, 133, 244),      # Google Blue
            'secondary': (52, 168, 83),     # Google Green
            'accent': (234, 67, 53),        # Google Red
            'text': (255, 255, 255),        # White
            'background': (33, 33, 33),     # Dark Gray
            'background_light': (66, 66, 66),  # Lighter Gray
            'roi_border': (52, 168, 83),    # Green
            'roi_corner': (255, 255, 255),  # White corners
            'confidence_high': (52, 168, 83),   # Green
            'confidence_medium': (251, 188, 5),  # Google Yellow
            'confidence_low': (234, 67, 53),    # Red
            'overlay': (33, 33, 33, 180)    # Semi-transparent overlay
        }
        
        # Font settings
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale_large = 1.0
        self.font_scale_medium = 0.7
        self.font_scale_small = 0.5
        self.font_thickness = 2
        self.font_thickness_small = 1
    
    def preprocess_image(self, roi, return_debug_image=False):
        """
        Preprocess the ROI for the MNIST model
        
        Args:
            roi: The region of interest to preprocess
            return_debug_image: If True, return the preprocessed image before normalization
                               for visualization purposes
        """
        # Resize to 28x28
        roi_resized = cv2.resize(roi, (self.roi_size, self.roi_size))
        
        # Convert to grayscale if it's not already
        if len(roi_resized.shape) == 3:
            roi_gray = cv2.cvtColor(roi_resized, cv2.COLOR_BGR2GRAY)
        else:
            roi_gray = roi_resized
        
        # Apply thresholding to better isolate the hand from background
        _, roi_thresh = cv2.threshold(roi_gray, 70, 255, cv2.THRESH_BINARY_INV)
        
        # Apply additional preprocessing to enhance features
        roi_processed = cv2.GaussianBlur(roi_thresh, (3, 3), 0)
        
        # If we need the debug image, return it before normalization
        if return_debug_image:
            return roi_processed
        
        # Normalize and reshape for the model
        roi_normalized = roi_processed / 255.0
        roi_input = roi_normalized.reshape(1, self.roi_size, self.roi_size, 1)
        
        return roi_input
    
    def predict(self, roi):
        """
        Make a prediction on the ROI
        """
        # Preprocess the ROI
        roi_input = self.preprocess_image(roi)
        
        # Make prediction
        try:
            predictions = self.model.predict(roi_input, verbose=0)
            predicted_class = np.argmax(predictions[0])
            confidence = predictions[0][predicted_class]
            
            # Lower the confidence threshold to detect more signs
            # but still maintain reasonable accuracy
            if confidence > 0.5 and predicted_class in self.label_map:
                return self.label_map[predicted_class], confidence
        except Exception as e:
            print(f"Prediction error: {e}")
        
        return None, 0.0
    
    def get_smoothed_prediction(self):
        """
        Get a smoothed prediction from the history with improved stability
        """
        if not self.prediction_history:
            return None
        
        # Count occurrences of each prediction
        prediction_counts = {}
        for pred in self.prediction_history:
            if pred is not None:
                prediction_counts[pred] = prediction_counts.get(pred, 0) + 1
        
        # Find the most common prediction
        if prediction_counts:
            most_common = max(prediction_counts.items(), key=lambda x: x[1])
            # Increase the threshold to 40% for more stability
            # This reduces false positives and makes predictions more consistent
            if most_common[1] >= len(self.prediction_history) * 0.4:
                return most_common[0]
            
            # If we have a previous prediction and it's still present in recent frames
            # with a reasonable frequency, maintain it for stability
            if (self.last_prediction in prediction_counts and 
                prediction_counts[self.last_prediction] >= len(self.prediction_history) * 0.25):
                return self.last_prediction
        
        return None
    
    def speak(self, text):
        """
        Speak the given text
        """
        if self.use_tts:
            self.tts_engine.say(text)
            self.tts_engine.runAndWait()
    
    def clear_sentence(self):
        """
        Clear the current sentence
        """
        self.current_sentence = []
    
    def process_frame(self, frame):
        """
        Process a video frame with responsive UI elements
        """
        # Create a copy of the frame for UI overlay
        display_frame = frame.copy()
        
        # Set ROI position dynamically if not set
        if not self.roi_position_set:
            frame_height, frame_width = frame.shape[:2]
            # Center the ROI in the frame
            self.roi_x = (frame_width - self.roi_width) // 2
            self.roi_y = (frame_height - self.roi_height) // 2 - 20  # Slightly above center
            self.roi_position_set = True
        
        # Create a semi-transparent overlay for the entire frame to improve contrast
        overlay = np.zeros_like(display_frame)
        
        # Add a semi-transparent overlay for the header with rounded corners
        header_height = 80
        overlay_header = display_frame.copy()
        cv2.rectangle(overlay_header, (0, 0), (display_frame.shape[1], header_height), 
                     self.colors['background'], -1)
        cv2.addWeighted(overlay_header, 0.8, display_frame, 0.2, 0, display_frame)
        
        # Add a semi-transparent overlay for the footer with rounded corners
        footer_height = 100
        footer_top = display_frame.shape[0] - footer_height
        overlay_footer = display_frame.copy()
        cv2.rectangle(overlay_footer, (0, footer_top), (display_frame.shape[1], display_frame.shape[0]), 
                     self.colors['background'], -1)
        cv2.addWeighted(overlay_footer, 0.8, display_frame, 0.2, 0, display_frame)
        
        # Draw ROI with enhanced visibility and style
        # First draw a semi-transparent background for the ROI area
        roi_overlay = display_frame.copy()
        cv2.rectangle(roi_overlay, 
                     (self.roi_x-5, self.roi_y-5), 
                     (self.roi_x + self.roi_width+5, self.roi_y + self.roi_height+5), 
                     self.colors['background_light'], -1)
        cv2.addWeighted(roi_overlay, 0.3, display_frame, 0.7, 0, display_frame)
        
        # Draw the main ROI rectangle with a more visible style
        cv2.rectangle(display_frame, 
                     (self.roi_x, self.roi_y), 
                     (self.roi_x + self.roi_width, self.roi_y + self.roi_height), 
                     self.colors['roi_border'], 2)
        
        # Add corner markers to the ROI for better visibility with white corners
        corner_length = 25
        corner_thickness = 4
        
        # Top-left
        cv2.line(display_frame, (self.roi_x, self.roi_y), (self.roi_x + corner_length, self.roi_y), 
                self.colors['roi_corner'], corner_thickness)
        cv2.line(display_frame, (self.roi_x, self.roi_y), (self.roi_x, self.roi_y + corner_length), 
                self.colors['roi_corner'], corner_thickness)
        
        # Top-right
        cv2.line(display_frame, (self.roi_x + self.roi_width, self.roi_y), 
                (self.roi_x + self.roi_width - corner_length, self.roi_y), 
                self.colors['roi_corner'], corner_thickness)
        cv2.line(display_frame, (self.roi_x + self.roi_width, self.roi_y), 
                (self.roi_x + self.roi_width, self.roi_y + corner_length), 
                self.colors['roi_corner'], corner_thickness)
        
        # Bottom-left
        cv2.line(display_frame, (self.roi_x, self.roi_y + self.roi_height), 
                (self.roi_x + corner_length, self.roi_y + self.roi_height), 
                self.colors['roi_corner'], corner_thickness)
        cv2.line(display_frame, (self.roi_x, self.roi_y + self.roi_height), 
                (self.roi_x, self.roi_y + self.roi_height - corner_length), 
                self.colors['roi_corner'], corner_thickness)
        
        # Bottom-right
        cv2.line(display_frame, (self.roi_x + self.roi_width, self.roi_y + self.roi_height), 
                (self.roi_x + self.roi_width - corner_length, self.roi_y + self.roi_height), 
                self.colors['roi_corner'], corner_thickness)
        cv2.line(display_frame, (self.roi_x + self.roi_width, self.roi_y + self.roi_height), 
                (self.roi_x + self.roi_width, self.roi_y + self.roi_height - corner_length), 
                self.colors['roi_corner'], corner_thickness)
        
        # Extract ROI
        roi = frame[self.roi_y:self.roi_y + self.roi_height, 
                   self.roi_x:self.roi_x + self.roi_width]
        
        # Create a copy of ROI for visualization
        roi_display = roi.copy()
        
        # Convert ROI to YCrCb color space for better skin detection across different lighting conditions
        roi_ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
        
        # Define range for skin color in YCrCb (works better across different skin tones)
        lower_skin_ycrcb = np.array([0, 135, 85], dtype=np.uint8)
        upper_skin_ycrcb = np.array([255, 180, 135], dtype=np.uint8)
        
        # Also try HSV color space as a backup
        roi_hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # Define range for skin color in HSV (wider range to accommodate more skin tones)
        lower_skin_hsv = np.array([0, 15, 60], dtype=np.uint8)
        upper_skin_hsv = np.array([25, 255, 255], dtype=np.uint8)
        
        # Create masks for skin color in both color spaces
        skin_mask_ycrcb = cv2.inRange(roi_ycrcb, lower_skin_ycrcb, upper_skin_ycrcb)
        skin_mask_hsv = cv2.inRange(roi_hsv, lower_skin_hsv, upper_skin_hsv)
        
        # Combine the masks for better detection
        skin_mask = cv2.bitwise_or(skin_mask_ycrcb, skin_mask_hsv)
        
        # Apply morphological operations to clean up the mask
        kernel = np.ones((3, 3), np.uint8)
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)
        
        # Apply the mask to the ROI
        skin_roi = cv2.bitwise_and(roi, roi, mask=skin_mask)
        
        # Create a debug visualization panel in the corner
        debug_panel_width = 200
        debug_panel_height = 200
        debug_panel_x = display_frame.shape[1] - debug_panel_width - 10
        debug_panel_y = 10
        
        # Create background for debug panel
        cv2.rectangle(display_frame, 
                     (debug_panel_x, debug_panel_y), 
                     (debug_panel_x + debug_panel_width, debug_panel_y + debug_panel_height), 
                     self.colors['background_light'], -1)
        
        # Add title to debug panel
        cv2.putText(display_frame, "Debug View", 
                   (debug_panel_x + 10, debug_panel_y + 20), 
                   self.font, self.font_scale_small, 
                   self.colors['text'], self.font_thickness_small)
        
        # Display the original ROI
        roi_small = cv2.resize(roi_display, (90, 90))
        display_frame[debug_panel_y + 30:debug_panel_y + 120, 
                     debug_panel_x + 10:debug_panel_x + 100] = roi_small
        
        # Display the skin mask
        skin_mask_colored = cv2.cvtColor(skin_mask, cv2.COLOR_GRAY2BGR)
        skin_mask_small = cv2.resize(skin_mask_colored, (90, 90))
        display_frame[debug_panel_y + 30:debug_panel_y + 120, 
                     debug_panel_x + 110:debug_panel_x + 200] = skin_mask_small
        
        # Display the processed ROI that will be sent to the model
        # Get the preprocessed image (before normalization)
        roi_processed = self.preprocess_image(skin_roi, return_debug_image=True)
        roi_processed_colored = cv2.cvtColor(roi_processed, cv2.COLOR_GRAY2BGR)
        roi_processed_small = cv2.resize(roi_processed_colored, (180, 60))
        display_frame[debug_panel_y + 130:debug_panel_y + 190, 
                     debug_panel_x + 10:debug_panel_x + 190] = roi_processed_small
        
        # Add labels
        cv2.putText(display_frame, "Original", 
                   (debug_panel_x + 20, debug_panel_y + 125), 
                   self.font, self.font_scale_small, 
                   self.colors['text'], self.font_thickness_small)
        
        cv2.putText(display_frame, "Skin Mask", 
                   (debug_panel_x + 120, debug_panel_y + 125), 
                   self.font, self.font_scale_small, 
                   self.colors['text'], self.font_thickness_small)
        
        cv2.putText(display_frame, "Model Input", 
                   (debug_panel_x + 60, debug_panel_y + 195), 
                   self.font, self.font_scale_small, 
                   self.colors['text'], self.font_thickness_small)
        
        # Use the skin-filtered ROI for prediction
        roi = skin_roi
        
        # Make prediction
        prediction, confidence = self.predict(roi)
        
        # Add prediction to history for smoothing
        if prediction:
            self.prediction_history.append(prediction)
        
        # Get smoothed prediction
        smoothed_prediction = self.get_smoothed_prediction()
        
        # Update current sentence and speak if needed
        if smoothed_prediction and smoothed_prediction != self.last_prediction:
            self.last_prediction = smoothed_prediction
            
            # Add a space if needed (when adding a new letter after a pause)
            if len(self.current_sentence) > 0 and not self.space_added:
                self.current_sentence.append(' ')
                self.space_added = True
                
            self.current_sentence.append(smoothed_prediction)
            
            # Speak the prediction if TTS is enabled and enough time has passed
            current_time = time.time()
            if self.use_tts and (current_time - self.last_spoken_time) > 1.5:
                self.speak(smoothed_prediction)
                self.last_spoken_time = current_time
        elif not smoothed_prediction:
            # Reset the space flag when no prediction is detected
            self.space_added = False
        
        # Display app title with modern styling
        title_x = 20
        title_y = 35
        
        # Add a subtle shadow effect for the title
        cv2.putText(display_frame, self.window_name, 
                   (title_x+2, title_y+2), self.font, self.font_scale_large, 
                   (0, 0, 0), self.font_thickness)
        
        cv2.putText(display_frame, self.window_name, 
                   (title_x, title_y), self.font, self.font_scale_large, 
                   self.colors['primary'], self.font_thickness)
        
        # Display the current sentence on the frame with better formatting
        sentence_text = "".join(self.current_sentence[-40:])  # Show last 40 characters
        if not sentence_text:
            sentence_text = "Your translated text will appear here..."
        
        # Create a more attractive background for the sentence text
        text_size = cv2.getTextSize(sentence_text, self.font, self.font_scale_large, self.font_thickness)[0]
        text_bg_padding = 15
        text_bg_x1 = 10
        text_bg_y1 = 45
        text_bg_x2 = min(text_bg_x1 + text_size[0] + text_bg_padding*2, display_frame.shape[1] - 10)
        text_bg_y2 = text_bg_y1 + text_size[1] + text_bg_padding
        
        # Draw a rounded rectangle background
        overlay = display_frame.copy()
        cv2.rectangle(overlay, (text_bg_x1, text_bg_y1), (text_bg_x2, text_bg_y2), 
                     self.colors['background_light'], -1)
        cv2.addWeighted(overlay, 0.7, display_frame, 0.3, 0, display_frame)
        
        # Add a subtle border
        cv2.rectangle(display_frame, (text_bg_x1, text_bg_y1), (text_bg_x2, text_bg_y2), 
                     self.colors['primary'], 1)
        
        cv2.putText(display_frame, sentence_text, (text_bg_x1 + text_bg_padding, text_bg_y1 + text_size[1] + 5), 
                   self.font, self.font_scale_large, 
                   self.colors['text'], self.font_thickness)
        
        # Display the current prediction and confidence with enhanced visual feedback
        if prediction:
            # Determine confidence level and color
            confidence_color = self.colors['confidence_low']
            confidence_text = "Low"
            if confidence > 0.9:
                confidence_color = self.colors['confidence_high']
                confidence_text = "High"
            elif confidence > 0.7:
                confidence_color = self.colors['confidence_medium']
                confidence_text = "Medium"
            
            # Create a background for the prediction display
            pred_bg_x1 = display_frame.shape[1] - 220
            pred_bg_y1 = 10
            pred_bg_x2 = display_frame.shape[1] - 10
            pred_bg_y2 = 70
            
            # Draw a semi-transparent background
            overlay = display_frame.copy()
            cv2.rectangle(overlay, (pred_bg_x1, pred_bg_y1), (pred_bg_x2, pred_bg_y2), 
                         self.colors['background_light'], -1)
            cv2.addWeighted(overlay, 0.7, display_frame, 0.3, 0, display_frame)
            
            # Add a colored border based on confidence
            cv2.rectangle(display_frame, (pred_bg_x1, pred_bg_y1), (pred_bg_x2, pred_bg_y2), 
                         confidence_color, 2)
            
            # Display detected letter with a larger font
            cv2.putText(display_frame, f"Detected: {prediction}", 
                       (pred_bg_x1 + 10, pred_bg_y1 + 25), 
                       self.font, self.font_scale_medium, 
                       self.colors['text'], self.font_thickness)
            
            # Display confidence with percentage and text indicator
            cv2.putText(display_frame, f"Confidence: {confidence:.0%} ({confidence_text})", 
                       (pred_bg_x1 + 10, pred_bg_y1 + 55), 
                       self.font, self.font_scale_medium, 
                       confidence_color, self.font_thickness)
        
        # Display instructions in the footer with improved styling
        instructions_y = display_frame.shape[0] - 80
        instructions_x = 20
        
        # Create a more organized instruction panel
        instructions = [
            {"key": "HAND", "action": "Place hand in box", "color": self.colors['roi_border']},
            {"key": "SPACE", "action": "Add space", "color": self.colors['primary']},
            {"key": "C", "action": "Clear sentence", "color": self.colors['accent']},
            {"key": "ESC", "action": "Exit", "color": self.colors['text']}
        ]
        
        # Calculate the width needed for each instruction
        key_width = 80
        spacing = 15
        
        for i, instr in enumerate(instructions):
            # Draw key background
            key_x1 = instructions_x
            key_y1 = instructions_y + (i * 25)
            key_x2 = key_x1 + key_width
            key_y2 = key_y1 + 20
            
            # Draw key background
            cv2.rectangle(display_frame, (key_x1, key_y1), (key_x2, key_y2), 
                         instr["color"], -1)
            
            # Draw key text
            cv2.putText(display_frame, instr["key"], 
                       (key_x1 + 10, key_y1 + 15), 
                       self.font, self.font_scale_small, 
                       self.colors['text'], self.font_thickness_small)
            
            # Draw action text
            cv2.putText(display_frame, instr["action"], 
                       (key_x2 + spacing, key_y1 + 15), 
                       self.font, self.font_scale_medium, 
                       self.colors['text'], self.font_thickness_small)
        
        return display_frame
    
    def add_space(self):
        """
        Add a space to the current sentence
        """
        if len(self.current_sentence) > 0:
            self.current_sentence.append(' ')
            self.space_added = True
            if self.use_tts:
                self.speak("space")
    
    def run(self):
        """
        Run the application with improved user experience
        """
        print("\n" + "="*50)
        print("Starting ASL Sign Language Translator...")
        print("="*50)
        
        # Initialize camera with error handling
        try:
            # Initialize camera
            print("Opening camera...")
            cap = cv2.VideoCapture(0)
            
            # Check if camera opened successfully
            if not cap.isOpened():
                print("✗ Error: Could not open camera.")
                return
                
            # Set camera properties for better quality
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            print("✓ Camera initialized successfully")
            
            # Display instructions
            print("\nControls:")
            print("  • Place your hand in the green box to sign")
            print("  • Press SPACE to add a space")
            print("  • Press C to clear the current sentence")
            print("  • Press ESC to exit the application")
            print("\nApplication is now running...")
        except Exception as e:
            print(f"✗ Error initializing camera: {str(e)}")
            return
        
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("Ignoring empty camera frame.")
                continue
            
            # Process the frame
            processed_frame = self.process_frame(frame)
            
            # Display the frame
            cv2.imshow(self.window_name, processed_frame)
            
            # Handle key presses
            key = cv2.waitKey(5) & 0xFF
            if key == 27:  # ESC key
                break
            elif key == ord('c'):  # Clear sentence
                self.clear_sentence()
                print("Sentence cleared")
            elif key == 32:  # SPACE key
                self.add_space()
                print("Space added")
        
        # Release resources
        print("Closing application...")
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    # Initialize the translator with improved error handling
    print("\n" + "*"*60)
    print("*  MNIST SIGN LANGUAGE TRANSLATOR  *")
    print("*"*60)
    
    try:
        # Show startup message
        print("\nInitializing application...")
        
        # Initialize with text-to-speech enabled
        translator = MNISTSignLanguageTranslator(use_tts=True)
        
        # Run the application
        translator.run()
        
    except FileNotFoundError:
        print("\n✗ ERROR: Model not found!")
        print("Please train the model first by running 'python train_mnist.py'")
        input("\nPress Enter to exit...")
    except Exception as e:
        print(f"\n✗ ERROR: {str(e)}")
        print("An unexpected error occurred. Please check your setup and try again.")
        input("\nPress Enter to exit...")