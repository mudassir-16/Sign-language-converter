import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import pyttsx3
import os
import time
from collections import deque
from model import create_model, load_model
from utils import preprocess_landmarks, draw_landmarks_on_image

class SignLanguageTranslator:
    def __init__(self, model_path=None, use_tts=False):
        # Initialize MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Initialize text-to-speech engine if enabled
        self.use_tts = use_tts
        if self.use_tts:
            self.tts_engine = pyttsx3.init()
            self.tts_engine.setProperty('rate', 150)
        
        # Load or create model
        if model_path and os.path.exists(model_path):
            self.model = load_model(model_path)
            print(f"Model loaded from {model_path}")
        else:
            self.model = create_model()
            print("New model created. Training required.")
        
        # Load labels
        self.labels = self._load_labels()
        
        # For smoothing predictions
        self.prediction_history = deque(maxlen=10)
        self.last_prediction = ""
        self.last_spoken_time = time.time()
        self.current_sentence = []
    
    def _load_labels(self):
        # In a real application, this would load from a file
        # For this example, we'll use a small set of ASL signs
        return {
            0: "Hello",
            1: "Thank you",
            2: "Yes",
            3: "No",
            4: "Please",
            5: "Sorry",
            6: "Help",
            7: "Good",
            8: "Bad",
            9: "I love you"
        }
    
    def process_frame(self, frame):
        # Convert the BGR image to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process the frame with MediaPipe Hands
        results = self.hands.process(rgb_frame)
        
        # Draw hand landmarks on the frame
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                self.mp_drawing.draw_landmarks(
                    frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                
                # Preprocess landmarks for model input
                landmarks = preprocess_landmarks(hand_landmarks)
                
                # Make prediction
                prediction = self.predict(landmarks)
                
                # Add prediction to history for smoothing
                if prediction:
                    self.prediction_history.append(prediction)
        
        # Get smoothed prediction
        smoothed_prediction = self.get_smoothed_prediction()
        
        # Update current sentence and speak if needed
        if smoothed_prediction and smoothed_prediction != self.last_prediction:
            self.last_prediction = smoothed_prediction
            self.current_sentence.append(smoothed_prediction)
            
            # Speak the prediction if TTS is enabled and enough time has passed
            current_time = time.time()
            if self.use_tts and (current_time - self.last_spoken_time) > 2.0:
                self.speak(smoothed_prediction)
                self.last_spoken_time = current_time
        
        # Display the current sentence on the frame
        sentence_text = " ".join(self.current_sentence[-5:])  # Show last 5 words
        cv2.putText(frame, sentence_text, (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        # Display the current prediction
        if smoothed_prediction:
            cv2.putText(frame, f"Current: {smoothed_prediction}", (10, 70), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        return frame
    
    def predict(self, landmarks):
        # Skip prediction if no landmarks
        if landmarks is None or len(landmarks) == 0:
            return None
        
        # Convert landmarks to model input format
        input_data = np.array([landmarks])
        
        # Make prediction
        try:
            predictions = self.model.predict(input_data)
            predicted_class = np.argmax(predictions[0])
            confidence = predictions[0][predicted_class]
            
            # Only return prediction if confidence is high enough
            if confidence > 0.7 and predicted_class in self.labels:
                return self.labels[predicted_class]
        except Exception as e:
            print(f"Prediction error: {e}")
        
        return None
    
    def get_smoothed_prediction(self):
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
            # Only return if it appears in at least 30% of recent frames
            if most_common[1] >= len(self.prediction_history) * 0.3:
                return most_common[0]
        
        return None
    
    def speak(self, text):
        if self.use_tts:
            self.tts_engine.say(text)
            self.tts_engine.runAndWait()
    
    def clear_sentence(self):
        self.current_sentence = []
    
    def run(self):
        cap = cv2.VideoCapture(0)
        
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("Ignoring empty camera frame.")
                continue
            
            # Process the frame
            processed_frame = self.process_frame(frame)
            
            # Display the frame
            cv2.imshow('Sign Language Translator', processed_frame)
            
            # Handle key presses
            key = cv2.waitKey(5) & 0xFF
            if key == 27:  # ESC key
                break
            elif key == ord('c'):  # Clear sentence
                self.clear_sentence()
        
        # Release resources
        cap.release()
        cv2.destroyAllWindows()
        self.hands.close()


if __name__ == "__main__":
    # Initialize the translator
    # If you have a trained model, specify the path: model_path="path/to/model.h5"
    translator = SignLanguageTranslator(use_tts=True)
    
    # Run the application
    translator.run()