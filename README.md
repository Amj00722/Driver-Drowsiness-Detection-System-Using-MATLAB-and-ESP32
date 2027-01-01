# Driver-Drowsiness-Detection-System-Using-MATLAB-and-ESP32
A real-time Driver Drowsiness Detection System developed using MATLAB and ESP32 to monitor driver alertness and provide warnings when signs of drowsiness are detected.
The system uses image processing and machine learning techniques to analyse eye conditions and detect yawning. When drowsiness is identified, an alert is generated through an ESP32-controlled LED.

Features

Real-time eye detection and monitoring.

Eye state classification (Open / Closed).

Yawning detection.

Image preprocessing using CLAHE.

Histogram of Oriented Gradients (HOG) feature extraction.

Machine learning-based eye classification using SVM.

ESP32-based hardware alert system.

Serial communication between MATLAB and ESP32.

Technologies Used

MATLAB

Image Processing

Machine Learning (SVM)

Histogram of Oriented Gradients (HOG)

ESP32 WROOM-32

Arduino IDE

Serial Communication

System Architecture

Camera captures the driver's face.

MATLAB processes the captured image.

Eye regions are extracted and preprocessed.

HOG and pixel-based features are extracted.

The trained SVM model classifies the eye state.

Yawning detection is performed using a separate trained model.

Drowsiness conditions trigger an alert through the ESP32.

Project Structure

MATLAB/ – MATLAB source code and trained models.

ESP32/ – Arduino code for hardware control.

Documentation/ – Project documentation and block diagrams.

Hardware Requirements

ESP32 WROOM-32

Computer with MATLAB

Camera

LED and connecting wires

Software Requirements

MATLAB

Arduino IDE

ESP32 Board Support Package

How to Run

Clone or download this repository.

Open the MATLAB project files.

Ensure the trained model files are available in the MATLAB working directory.

Connect the ESP32 to the computer.

Configure the appropriate serial communication port.

Upload the Arduino code to the ESP32.

Run the main MATLAB script.

Allow camera access and test the detection system.

Note

The original training dataset is not included in this repository. Pre-trained model files are provided for running the detection system, subject to their availability in the repository.

Project Status

Developed as an academic project exploring digital signal processing, image processing, machine learning and embedded hardware integration.
