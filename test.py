import cv2
import mediapipe as mp
import numpy as np
import os
from utils import preprocess_landmarks, draw_landmarks_on_image, extract_hand_roi, create_debug_view

def test_hand_detection():
    """
    Test the hand detection and landmark extraction functionality
    """
    print("Testing hand detection...")
    
    # Initialize MediaPipe Hands
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("Ignoring empty camera frame.")
            continue
        
        # Convert the BGR image to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process the frame with MediaPipe Hands
        results = hands.process(rgb_frame)
        
        # Draw hand landmarks on the frame
        annotated_frame = draw_landmarks_on_image(frame, results)
        
        # Extract hand ROI if hand is detected
        hand_roi = None
        if results.multi_hand_landmarks:
            hand_roi = extract_hand_roi(frame, results.multi_hand_landmarks[0])
        
        # Create debug view
        debug_view = create_debug_view(annotated_frame, hand_roi, "Test Mode")
        
        # Display the frame
        cv2.imshow('Hand Detection Test', debug_view)
        
        # Display landmark data if hand is detected
        if results.multi_hand_landmarks:
            landmarks = preprocess_landmarks(results.multi_hand_landmarks[0])
            if landmarks is not None:
                print(f"Detected {len(landmarks)} landmark features")
        
        # Exit on ESC
        if cv2.waitKey(5) & 0xFF == 27:
            break
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print("Hand detection test completed.")

def test_preprocessing():
    """
    Test the preprocessing functions
    """
    print("Testing preprocessing functions...")
    
    # Initialize MediaPipe Hands
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.5
    )
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    
    # Capture a single frame
    success, frame = cap.read()
    if not success:
        print("Failed to capture frame.")
        return
    
    # Convert the BGR image to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Process the frame with MediaPipe Hands
    results = hands.process(rgb_frame)
    
    # Test preprocessing if hand is detected
    if results.multi_hand_landmarks:
        # Preprocess landmarks
        landmarks = preprocess_landmarks(results.multi_hand_landmarks[0])
        
        if landmarks is not None:
            print(f"Preprocessed landmarks shape: {landmarks.shape}")
            print(f"Landmark values range: [{np.min(landmarks)}, {np.max(landmarks)}]")
            print("Preprocessing test passed.")
        else:
            print("Preprocessing test failed: Could not preprocess landmarks.")
    else:
        print("Preprocessing test skipped: No hand detected.")
    
    # Release resources
    cap.release()
    hands.close()

def main():
    print("Running tests for Sign Language Translator...")
    
    # Test hand detection
    test_hand_detection()
    
    # Test preprocessing
    test_preprocessing()
    
    print("All tests completed.")

if __name__ == "__main__":
    main()