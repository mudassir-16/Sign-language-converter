# Sign Language to Text Translator

A real-time sign language recognition system that translates American Sign Language (ASL) hand gestures into English text using computer vision and machine learning techniques.

## Features

- Real-time hand tracking and gesture recognition using webcam input
- Translation of ASL hand gestures to English text
- Text-to-speech functionality for voice output
- Data collection tool for creating custom gesture datasets
- Training pipeline for the gesture recognition model

## Technologies Used

- **OpenCV**: For webcam capture and image processing
- **MediaPipe Hands**: For accurate hand tracking and landmark detection
- **TensorFlow/Keras**: For building and training the gesture recognition model (CNN/RNN architecture)
- **pyttsx3**: For text-to-speech conversion
- **NumPy**: For numerical operations and data manipulation
- **scikit-learn**: For data preprocessing and model evaluation

## Installation

1. Clone this repository
2. Install the required dependencies:

```
pip install -r requirements.txt
```

## Usage

### Data Collection

Before using the translator, you need to collect training data for the gestures you want to recognize:

```
python data_collection.py
```

Instructions:
- Press keys 0-9 to select which gesture to record (see labels in the application)
- Press SPACE to start/stop recording samples
- Press S to manually save the collected data
- Press ESC to exit

### Training the Model

After collecting data, train the recognition model:

```
python train.py
```

This will train the model on your collected data and save it as `model.h5`.

### Training with MNIST Sign Language Dataset

Alternatively, you can train the model using the included MNIST sign language dataset:

```
python train_mnist.py
```

This will train a CNN model on the MNIST sign language dataset (which includes 24 static hand gestures from the ASL alphabet) and save it as `mnist_model.h5`.

### Running the Translator

To start the sign language translator:

```
python app.py
```

To start the MNIST-based sign language translator (after training with MNIST dataset):

```
python app_mnist.py
```

Controls:
- Press C to clear the current sentence
- Press ESC to exit

The MNIST translator uses a region of interest (ROI) box where you should place your hand to make signs, while the MediaPipe-based translator tracks your hand anywhere in the frame.

## Project Structure

- `app.py`: Main application for sign language translation using MediaPipe
- `app_mnist.py`: Alternative application using the MNIST dataset approach
- `model.py`: Neural network model architecture and training functions
- `utils.py`: Utility functions for preprocessing and visualization
- `data_collection.py`: Tool for collecting gesture training data
- `train.py`: Script for training the gesture recognition model
- `train_mnist.py`: Script for training with the MNIST sign language dataset
- `test.py`: Testing script for the application components
- `launcher.py`: GUI application to easily launch different components
- `requirements.txt`: List of required Python packages
- `archive/`: Directory containing the MNIST sign language dataset

## Customization

### Adding New Gestures

To add new gestures to recognize:

1. Modify the labels dictionary in `data_collection.py` and `app.py`
2. Run data collection for the new gestures
3. Retrain the model

### Improving Model Performance

To improve recognition accuracy:

1. Collect more training samples per gesture
2. Adjust model architecture in `model.py`
3. Experiment with different preprocessing techniques in `utils.py`

## Future Enhancements

- Support for full sentence construction with grammar
- Integration with NLP for more natural language output
- Support for different sign languages beyond ASL
- Mobile application version
- Real-time translation of continuous signing

## License

This project is licensed under the MIT License - see the LICENSE file for details.