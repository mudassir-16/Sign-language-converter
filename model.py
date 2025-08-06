import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model as keras_load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Conv1D, MaxPooling1D, Flatten, BatchNormalization
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import numpy as np
import os

# Number of hand landmarks from MediaPipe (21 landmarks with x, y, z coordinates)
NUM_LANDMARKS = 21
NUM_COORDINATES = 3  # x, y, z
INPUT_SHAPE = NUM_LANDMARKS * NUM_COORDINATES

# Number of classes (signs) to recognize
NUM_CLASSES = 10  # Matches the number of labels in the translator class

def create_model():
    """
    Create a hybrid CNN-LSTM model for sign language recognition
    """
    model = Sequential([
        # Reshape input to be suitable for Conv1D
        tf.keras.layers.Reshape((NUM_LANDMARKS, NUM_COORDINATES), input_shape=(INPUT_SHAPE,)),
        
        # CNN layers for spatial feature extraction
        Conv1D(64, kernel_size=3, activation='relu'),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.2),
        
        Conv1D(128, kernel_size=3, activation='relu'),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.2),
        
        # LSTM layer for temporal feature extraction
        LSTM(128, return_sequences=True),
        Dropout(0.3),
        LSTM(64),
        Dropout(0.3),
        
        # Dense layers for classification
        Dense(64, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        Dense(NUM_CLASSES, activation='softmax')
    ])
    
    # Compile the model
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def load_model(model_path):
    """
    Load a trained model from disk
    """
    try:
        return keras_load_model(model_path)
    except Exception as e:
        print(f"Error loading model: {e}")
        return create_model()

def train_model(model, X_train, y_train, X_val, y_val, epochs=50, batch_size=32, model_save_path='model.h5'):
    """
    Train the model with the provided data
    """
    # Create callbacks
    checkpoint = ModelCheckpoint(
        model_save_path, 
        monitor='val_accuracy', 
        save_best_only=True, 
        mode='max', 
        verbose=1
    )
    
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    )
    
    # Train the model
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[checkpoint, early_stopping]
    )
    
    return history

def prepare_data_for_training(landmarks_data, labels, test_split=0.2):
    """
    Prepare the data for training by converting to numpy arrays and splitting into train/test sets
    
    Args:
        landmarks_data: List of landmark arrays
        labels: List of label indices
        test_split: Fraction of data to use for testing
    
    Returns:
        X_train, X_test, y_train, y_test
    """
    # Convert to numpy arrays
    X = np.array(landmarks_data)
    
    # Convert labels to one-hot encoding
    y = tf.keras.utils.to_categorical(labels, num_classes=NUM_CLASSES)
    
    # Split data
    indices = np.random.permutation(len(X))
    test_size = int(len(X) * test_split)
    test_indices = indices[:test_size]
    train_indices = indices[test_size:]
    
    X_train, X_test = X[train_indices], X[test_indices]
    y_train, y_test = y[train_indices], y[test_indices]
    
    return X_train, X_test, y_train, y_test

def evaluate_model(model, X_test, y_test):
    """
    Evaluate the model on test data
    """
    loss, accuracy = model.evaluate(X_test, y_test)
    print(f"Test Loss: {loss:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")
    return loss, accuracy