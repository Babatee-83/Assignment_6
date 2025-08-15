# Fashion MNIST Classification using a CNN in Python and R

# Project Description

This project provides a solution for classifying images from the **Fashion MNIST** dataset using a six-layer Convolutional Neural Network (CNN). The purpose of this task is to serve as a foundational step for a larger project involving user profile image classification for targeted marketing.

The solution is implemented in both **Python** (using TensorFlow/Keras) and **R** (using the Keras R package), with the core logic encapsulated in classes for modularity and reusability.

## Repository Structure

The project is organized into two main directories:

python/`: Contains the Python implementation.
-   `r/`: Contains the R implementation.

---

#  Python Implementation

# Prerequisites

-   Python 3.8+
-   `pip` package manager

# Setup and Installation

1.  **Clone the repository** (or download the files) and navigate to the `python` directory.

2.  **Create a virtual environment** (recommended):
 
 
3.  **Install the required packages** 
    ```
    tensorflow>=2.10.0
    numpy
    matplotlib
    ```

# Running the Script

Execute the script from the terminal:


The script will:

Load and preprocess the Fashion MNIST dataset.

Build the 6-layer CNN model and print its summary.

Train the model for 5 epochs.

Evaluate the model on the test set.

Make predictions on two sample test images and display the results using matplotlib.


 R Implementation
Prerequisites
R (latest version recommended)

RStudio (recommended for an easier experience)

Setup and Installation
Open R or RStudio.

Install the required packages by running the following commands in the R console:

install.packages("keras")
install.packages("tensorflow")
install.packages("R6")

Install the Keras backend (TensorFlow). This step is crucial and only needs to be done once.

library(keras)
install_keras()


Running the Script

Set your working directory in R/RStudio to the r folder.
Execute the script using the source command: