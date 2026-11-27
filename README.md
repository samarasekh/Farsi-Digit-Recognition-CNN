# Persian Handwritten Digit Recognition Using CNN

## Project Overview

This educational project is a graphical Python application designed to recognize handwritten Persian digits (0–9) using a Convolutional Neural Network (CNN).

The application uses TensorFlow and Tkinter to provide an interactive environment for training a neural network, evaluating its performance, and predicting handwritten digits from new images.

## Features

- Graphical user interface developed with Tkinter
- Selection of training and testing datasets
- Support for ten digit classes (0–9)
- Image preprocessing and grayscale conversion
- Image resizing to 28×28 pixels
- Pixel normalization
- CNN model construction using TensorFlow/Keras
- Training and validation monitoring
- Model evaluation using test data
- Saving the trained model
- Prediction of new handwritten digit images
- Displaying prediction confidence

## Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- Pillow
- Tkinter

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Dataset Structure

The dataset must contain two main folders: `Train` and `Test`.

Each folder must contain ten subfolders named:

`class_0` to `class_9`

Each class folder contains images of the corresponding handwritten digit.
https://www.kaggle.com/datasets/amirmahdiabbootalebi/persian-handwritten-digits
## How to Run

1. Clone or download this repository.
2. Install the required libraries.
3. Run the Python application:

```bash
python farsi_digit_recognition.py
```

4. Select the Train and Test folders.
5. Specify the number of training epochs.
6. Start the CNN training process.
7. After training, select a new handwritten digit image.
8. Click the prediction button to see the recognized digit and confidence score.

## CNN Architecture

The model consists of:

- Input layer: 28×28 grayscale image
- First convolutional layer: 32 filters
- First max-pooling layer
- Second convolutional layer: 64 filters
- Second max-pooling layer
- Flatten layer
- Dense layer with 128 neurons
- Dropout layer
- Output layer with 10 neurons and Softmax activation

## Educational Objectives

This project demonstrates practical applications of:

- Artificial Neural Networks
- Convolutional Neural Networks
- Image preprocessing
- Supervised Machine Learning
- Model training and evaluation
- Image classification
- Handwritten digit recognition

## Author

Samaneh Rasekh

## License

This project is intended for educational and research purposes.