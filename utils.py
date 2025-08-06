import cv2
import numpy as np
import mediapipe as mp

# Initialize MediaPipe drawing utilities
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_hands = mp.solutions.hands

def preprocess_landmarks(hand_landmarks):
    """
    Convert MediaPipe hand landmarks to a flat array of coordinates
    normalized relative to the hand bounding box
    
    Args:
        hand_landmarks: MediaPipe hand landmarks
        
    Returns:
        Flattened array of normalized landmark coordinates
    """
    if not hand_landmarks:
        return None
    
    # Extract landmark coordinates
    points = []
    for landmark in hand_landmarks.landmark:
        points.append([landmark.x, landmark.y, landmark.z])
    
    # Convert to numpy array
    points = np.array(points)
    
    # Normalize coordinates to be relative to hand bounding box
    x_min, y_min = np.min(points[:, 0]), np.min(points[:, 1])
    x_max, y_max = np.max(points[:, 0]), np.max(points[:, 1])
    
    # Avoid division by zero
    x_range = x_max - x_min if x_max > x_min else 1.0
    y_range = y_max - y_min if y_max > y_min else 1.0
    
    # Normalize
    for i in range(len(points)):
        points[i, 0] = (points[i, 0] - x_min) / x_range
        points[i, 1] = (points[i, 1] - y_min) / y_range
    
    # Flatten the array
    return points.flatten()

def draw_landmarks_on_image(image, results):
    """
    Draw hand landmarks and connections on the image
    
    Args:
        image: Input image
        results: MediaPipe hand detection results
        
    Returns:
        Image with landmarks drawn
    """
    # Make a copy of the image
    annotated_image = image.copy()
    
    # Draw hand landmarks
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                annotated_image,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style()
            )
    
    return annotated_image

def extract_hand_roi(image, hand_landmarks):
    """
    Extract a region of interest (ROI) around the detected hand
    
    Args:
        image: Input image
        hand_landmarks: MediaPipe hand landmarks
        
    Returns:
        ROI image containing just the hand
    """
    if not hand_landmarks:
        return None
    
    # Get image dimensions
    h, w, _ = image.shape
    
    # Extract landmark coordinates
    points = []
    for landmark in hand_landmarks.landmark:
        points.append([int(landmark.x * w), int(landmark.y * h)])
    
    # Convert to numpy array
    points = np.array(points)
    
    # Get bounding box with padding
    padding = 20
    x_min = max(0, np.min(points[:, 0]) - padding)
    y_min = max(0, np.min(points[:, 1]) - padding)
    x_max = min(w, np.max(points[:, 0]) + padding)
    y_max = min(h, np.max(points[:, 1]) + padding)
    
    # Extract ROI
    roi = image[int(y_min):int(y_max), int(x_min):int(x_max)]
    
    return roi

def apply_text_overlay(image, text, position=(10, 30), font_scale=1, color=(0, 0, 255), thickness=2):
    """
    Apply text overlay to an image
    
    Args:
        image: Input image
        text: Text to overlay
        position: Position of the text
        font_scale: Font scale
        color: Text color (BGR)
        thickness: Text thickness
        
    Returns:
        Image with text overlay
    """
    # Make a copy of the image
    annotated_image = image.copy()
    
    # Add text
    cv2.putText(
        annotated_image,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        thickness
    )
    
    return annotated_image

def create_debug_view(frame, hand_roi=None, prediction=None):
    """
    Create a debug view with the original frame, hand ROI, and prediction
    
    Args:
        frame: Original frame
        hand_roi: Hand region of interest
        prediction: Current prediction
        
    Returns:
        Debug view image
    """
    # Create a black canvas
    h, w, _ = frame.shape
    debug_view = np.zeros((h, w * 2, 3), dtype=np.uint8)
    
    # Add original frame
    debug_view[0:h, 0:w] = frame
    
    # Add hand ROI if available
    if hand_roi is not None:
        roi_h, roi_w, _ = hand_roi.shape
        # Resize ROI to fit in the debug view
        max_roi_h = h // 2
        max_roi_w = w // 2
        scale = min(max_roi_h / roi_h, max_roi_w / roi_w)
        resized_roi = cv2.resize(hand_roi, (int(roi_w * scale), int(roi_h * scale)))
        
        # Place ROI in the top-right corner
        roi_h, roi_w, _ = resized_roi.shape
        debug_view[50:50+roi_h, w+50:w+50+roi_w] = resized_roi
    
    # Add prediction if available
    if prediction:
        cv2.putText(
            debug_view,
            f"Prediction: {prediction}",
            (w + 50, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )
    
    return debug_view