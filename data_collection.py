import cv2
import mediapipe as mp
import numpy as np
import os
import time
import json
from utils import preprocess_landmarks, draw_landmarks_on_image

class DataCollector:
    def __init__(self, data_dir="dataset"):
        # Create data directory if it doesn't exist
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        
        # Initialize MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,  # Only track one hand for data collection
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        
        # Labels dictionary
        self.labels = {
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
        
        # Save labels to file
        with open(os.path.join(data_dir, "labels.json"), "w") as f:
            json.dump(self.labels, f)
        
        # Data collection variables
        self.current_label = None
        self.collecting = False
        self.countdown = 0
        self.samples_collected = 0
        self.max_samples = 100  # Samples per label
        
        # Load existing data if available
        self.data = self._load_existing_data()
    
    def _load_existing_data(self):
        """
        Load existing data from files
        """
        data = {label_id: [] for label_id in self.labels.keys()}
        
        # Check for existing data files
        for label_id in self.labels.keys():
            data_file = os.path.join(self.data_dir, f"label_{label_id}.npy")
            if os.path.exists(data_file):
                try:
                    label_data = np.load(data_file)
                    data[label_id] = label_data.tolist()
                    print(f"Loaded {len(label_data)} samples for label {self.labels[label_id]}")
                except Exception as e:
                    print(f"Error loading data for label {label_id}: {e}")
        
        return data
    
    def save_data(self):
        """
        Save collected data to files
        """
        for label_id, samples in self.data.items():
            if samples:
                data_file = os.path.join(self.data_dir, f"label_{label_id}.npy")
                np.save(data_file, np.array(samples))
                print(f"Saved {len(samples)} samples for label {self.labels[label_id]}")
    
    def process_frame(self, frame):
        """
        Process a video frame for data collection
        """
        # Convert the BGR image to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process the frame with MediaPipe Hands
        results = self.hands.process(rgb_frame)
        
        # Draw hand landmarks on the frame
        annotated_frame = draw_landmarks_on_image(frame, results)
        
        # Collect data if in collection mode
        if self.collecting and self.current_label is not None:
            if self.countdown > 0:
                # Display countdown
                cv2.putText(annotated_frame, f"Starting in {self.countdown}...", (10, 70), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                self.countdown -= 1
            else:
                # Collect data if hand is detected
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        # Preprocess landmarks for model input
                        landmarks = preprocess_landmarks(hand_landmarks)
                        
                        if landmarks is not None:
                            # Add to data collection
                            self.data[self.current_label].append(landmarks)
                            self.samples_collected += 1
                            
                            # Display progress
                            cv2.putText(annotated_frame, f"Collected: {self.samples_collected}/{self.max_samples}", 
                                        (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                            
                            # Stop collecting if we have enough samples
                            if self.samples_collected >= self.max_samples:
                                self.collecting = False
                                self.save_data()
                                print(f"Finished collecting data for {self.labels[self.current_label]}")
        
        # Display current status
        status_text = "Ready to collect data"
        if self.collecting:
            status_text = f"Collecting data for: {self.labels[self.current_label]}"
        
        cv2.putText(annotated_frame, status_text, (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        # Display instructions
        cv2.putText(annotated_frame, "Press 0-9 to select label", (10, frame.shape[0] - 90), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(annotated_frame, "Press SPACE to start/stop collection", (10, frame.shape[0] - 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(annotated_frame, "Press S to save data", (10, frame.shape[0] - 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return annotated_frame
    
    def start_collection(self, label_id):
        """
        Start collecting data for a specific label
        """
        if label_id in self.labels:
            self.current_label = label_id
            self.collecting = True
            self.countdown = 3  # 3 second countdown
            self.samples_collected = 0
            print(f"Starting data collection for {self.labels[label_id]}")
    
    def stop_collection(self):
        """
        Stop data collection
        """
        if self.collecting:
            self.collecting = False
            self.save_data()
            print(f"Stopped data collection for {self.labels[self.current_label]}")
    
    def toggle_collection(self):
        """
        Toggle data collection on/off
        """
        if self.collecting:
            self.stop_collection()
        else:
            if self.current_label is not None:
                self.start_collection(self.current_label)
    
    def run(self):
        """
        Run the data collection application
        """
        cap = cv2.VideoCapture(0)
        
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("Ignoring empty camera frame.")
                continue
            
            # Process the frame
            processed_frame = self.process_frame(frame)
            
            # Display the frame
            cv2.imshow('Sign Language Data Collection', processed_frame)
            
            # Handle key presses
            key = cv2.waitKey(5) & 0xFF
            if key == 27:  # ESC key
                break
            elif key == 32:  # SPACE key
                self.toggle_collection()
            elif key == ord('s'):  # S key
                self.save_data()
                print("Data saved manually")
            elif key >= ord('0') and key <= ord('9'):  # Number keys
                label_id = key - ord('0')
                self.current_label = label_id
                print(f"Selected label: {self.labels[label_id]}")
        
        # Release resources
        cap.release()
        cv2.destroyAllWindows()
        self.hands.close()
        self.save_data()


if __name__ == "__main__":
    collector = DataCollector()
    collector.run()