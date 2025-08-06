import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from model import create_model, train_model, evaluate_model

def load_mnist_dataset(train_csv_path, test_csv_path):
    """
    Load the Sign Language MNIST dataset from CSV files
    
    Args:
        train_csv_path: Path to the training CSV file
        test_csv_path: Path to the testing CSV file
        
    Returns:
        X_train, X_test, y_train, y_test, label_names
    """
    print(f"Loading training data from {train_csv_path}...")
    train_data = pd.read_csv(train_csv_path)
    
    print(f"Loading test data from {test_csv_path}...")
    test_data = pd.read_csv(test_csv_path)
    
    # Extract labels and pixel values
    y_train = train_data['label'].values
    y_test = test_data['label'].values
    
    # Drop the label column to get the pixel values
    X_train = train_data.drop('label', axis=1).values
    X_test = test_data.drop('label', axis=1).values
    
    # Reshape the data to 28x28 images
    X_train = X_train.reshape(-1, 28, 28, 1)
    X_test = X_test.reshape(-1, 28, 28, 1)
    
    # Normalize the data
    X_train = X_train / 255.0
    X_test = X_test / 255.0
    
    # Define the number of classes (25 for ASL 0-24)
    num_classes = 25
    
    # Convert labels to one-hot encoding
    y_train = to_categorical(y_train, num_classes=num_classes)
    y_test = to_categorical(y_test, num_classes=num_classes)
    
    # Create label names (ASL alphabet excluding J which requires motion)
    label_names = {
        0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F', 6: 'G', 7: 'H', 8: 'I',
        9: 'K', 10: 'L', 11: 'M', 12: 'N', 13: 'O', 14: 'P', 15: 'Q', 16: 'R',
        17: 'S', 18: 'T', 19: 'U', 20: 'V', 21: 'W', 22: 'X', 23: 'Y', 24: 'Z'
    }
    
    print(f"Loaded {X_train.shape[0]} training samples and {X_test.shape[0]} test samples")
    print(f"Number of classes: {num_classes}")
    
    return X_train, X_test, y_train, y_test, label_names

def create_mnist_model(input_shape, num_classes):
    """
    Create a CNN model for the Sign Language MNIST dataset
    
    Args:
        input_shape: Shape of the input images
        num_classes: Number of classes to predict
        
    Returns:
        Compiled Keras model
    """
    model = tf.keras.Sequential([
        # Convolutional layers
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Dropout(0.2),
        
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Dropout(0.2),
        
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Dropout(0.2),
        
        # Flatten and dense layers
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(512, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    
    # Compile the model
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(f"Model created with output shape: (None, {num_classes})")
    return model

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
    plt.savefig('mnist_training_history.png')
    plt.close()

def visualize_samples(X, y, label_names, num_samples=10):
    """
    Visualize random samples from the dataset
    
    Args:
        X: Image data
        y: One-hot encoded labels
        label_names: Dictionary mapping label indices to names
        num_samples: Number of samples to visualize
    """
    # Convert one-hot encoded labels back to indices
    y_indices = np.argmax(y, axis=1)
    
    # Create a figure
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    axes = axes.flatten()
    
    # Select random samples
    indices = np.random.choice(len(X), num_samples, replace=False)
    
    # Plot each sample
    for i, idx in enumerate(indices):
        # Get the image and label
        img = X[idx].squeeze()
        label = y_indices[idx]
        label_name = label_names[label]
        
        # Plot the image
        axes[i].imshow(img, cmap='gray')
        axes[i].set_title(f"Label: {label_name}")
        axes[i].axis('off')
    
    # Save the figure
    plt.tight_layout()
    plt.savefig('mnist_samples.png')
    plt.close()

def main():
    # Define paths to the dataset
    train_csv_path = os.path.join('archive', 'sign_mnist_train.csv')
    test_csv_path = os.path.join('archive', 'sign_mnist_test.csv')
    
    # Check if the dataset exists
    if not os.path.exists(train_csv_path) or not os.path.exists(test_csv_path):
        print("Dataset files not found. Please make sure the CSV files are in the 'archive' directory.")
        return
    
    # Load the dataset
    X_train, X_test, y_train, y_test, label_names = load_mnist_dataset(train_csv_path, test_csv_path)
    
    # Visualize some samples
    visualize_samples(X_train, y_train, label_names)
    
    # Create the model
    input_shape = X_train[0].shape
    num_classes = len(label_names)
    model = create_mnist_model(input_shape, num_classes)
    
    # Print model summary
    model.summary()
    
    # Create callbacks
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        'mnist_model.h5', 
        monitor='val_accuracy', 
        save_best_only=True, 
        mode='max', 
        verbose=1
    )
    
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    )
    
    # Train the model
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=30,
        batch_size=64,
        callbacks=[checkpoint, early_stopping]
    )
    
    # Plot training history
    plot_training_history(history)
    
    # Evaluate the model
    loss, accuracy = model.evaluate(X_test, y_test)
    print(f"Test Loss: {loss:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")
    
    print("Training complete. Model saved as 'mnist_model.h5'")

if __name__ == "__main__":
    import tensorflow as tf
    print(f"TensorFlow version: {tf.__version__}")
    main()