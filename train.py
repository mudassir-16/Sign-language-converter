import os
import numpy as np
import json
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from model import create_model, train_model, evaluate_model

def load_dataset(data_dir="dataset"):
    """
    Load the dataset from the data directory
    
    Args:
        data_dir: Directory containing the dataset files
        
    Returns:
        X: Features (landmark data)
        y: Labels
        label_map: Mapping from label indices to label names
    """
    # Load labels
    try:
        with open(os.path.join(data_dir, "labels.json"), "r") as f:
            label_map = json.load(f)
    except FileNotFoundError:
        print("Labels file not found. Please run data collection first.")
        return None, None, None
    
    # Convert string keys to integers if needed
    label_map = {int(k): v for k, v in label_map.items()}
    
    # Load data for each label
    X = []
    y = []
    
    for label_id in label_map.keys():
        data_file = os.path.join(data_dir, f"label_{label_id}.npy")
        if os.path.exists(data_file):
            try:
                label_data = np.load(data_file)
                X.extend(label_data)
                y.extend([label_id] * len(label_data))
                print(f"Loaded {len(label_data)} samples for label {label_map[label_id]}")
            except Exception as e:
                print(f"Error loading data for label {label_id}: {e}")
    
    if not X:
        print("No data found. Please run data collection first.")
        return None, None, None
    
    return np.array(X), np.array(y), label_map

def plot_training_history(history):
    """
    Plot the training history
    
    Args:
        history: Training history from model.fit()
    """
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot accuracy
    ax1.plot(history.history['accuracy'])
    ax1.plot(history.history['val_accuracy'])
    ax1.set_title('Model Accuracy')
    ax1.set_ylabel('Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.legend(['Train', 'Validation'], loc='lower right')
    
    # Plot loss
    ax2.plot(history.history['loss'])
    ax2.plot(history.history['val_loss'])
    ax2.set_title('Model Loss')
    ax2.set_ylabel('Loss')
    ax2.set_xlabel('Epoch')
    ax2.legend(['Train', 'Validation'], loc='upper right')
    
    # Save the figure
    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.close()

def main():
    # Load dataset
    X, y, label_map = load_dataset()
    if X is None:
        return
    
    print(f"Dataset loaded: {len(X)} samples, {len(set(y))} classes")
    
    # Split data into training and validation sets
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Convert labels to one-hot encoding
    from tensorflow.keras.utils import to_categorical
    num_classes = len(label_map)
    y_train_cat = to_categorical(y_train, num_classes=num_classes)
    y_val_cat = to_categorical(y_val, num_classes=num_classes)
    
    # Create model
    model = create_model()
    
    # Train model
    history = train_model(
        model, 
        X_train, y_train_cat, 
        X_val, y_val_cat,
        epochs=50,
        batch_size=32,
        model_save_path='model.h5'
    )
    
    # Plot training history
    plot_training_history(history)
    
    # Evaluate model
    evaluate_model(model, X_val, y_val_cat)
    
    print("Training complete. Model saved as 'model.h5'")

if __name__ == "__main__":
    main()