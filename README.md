\# CIFAR-10 Image Classification Using CNN



\## Project Overview



This project implements an image classification system using a Convolutional Neural Network (CNN) trained on the CIFAR-10 dataset.



The model classifies images into 10 different categories. An interactive web application was also developed using Streamlit, allowing users to upload images and view classification predictions.



\## Dataset



The CIFAR-10 dataset contains 60,000 color images distributed across 10 classes.



\- Training images: 50,000

\- Testing images: 10,000

\- Image size: 32 × 32 pixels

\- Color channels: RGB

\- Number of classes: 10



\### Classes



1\. Airplane

2\. Automobile

3\. Bird

4\. Cat

5\. Deer

6\. Dog

7\. Frog

8\. Horse

9\. Ship

10\. Truck



\## Data Preprocessing



The following preprocessing steps were performed:



\- Loading the CIFAR-10 dataset.

\- Normalizing pixel values to the range \[0, 1].

\- Converting class labels into one-hot encoded vectors.

\- Splitting the training data into training and validation subsets.



\## Model Architecture



A Convolutional Neural Network (CNN) was developed using TensorFlow and Keras.



The architecture includes:



\- Convolutional layers

\- Batch Normalization

\- Max Pooling

\- Dropout

\- Fully Connected layers

\- Softmax output layer



\## Model Performance



The final CNN model achieved the following results on the test dataset:



| Metric | Result |

|---|---:|

| Test Accuracy | 83.23% |

| Test Loss | 0.525486 |



\## Streamlit Dashboard



An interactive dashboard was developed using Streamlit.



Main features:



\- Project overview

\- CIFAR-10 dataset information

\- Image upload and prediction

\- Predicted class display

\- Prediction confidence scores



\## Project Structure



```text

CIFAR10\_Image\_Classification/

│

├── app/

│   └── app.py

│

├── data/

│   └── cifar-10-batches-py/

│

├── figures/

│   ├── cnn\_accuracy\_history.png

│   ├── cnn\_confusion\_matrix.png

│   ├── cnn\_loss\_history.png

│   ├── class\_distribution.png

│   ├── image\_prediction\_probabilities.png

│   ├── pixel\_intensity\_distribution.png

│   ├── rgb\_channels.png

│   └── sample\_images.png

│

├── models/

│   └── final\_cnn\_model.keras

│

├── notebooks/

│   └── data\_exploration.ipynb

│

├── results/

│

├──  README.md

├──  requirements.txt

└──.gitignore

```



\## Installation



Install the required Python libraries:



```bash

pip install tensorflow streamlit numpy pandas matplotlib pillow

```


## Important Notes

The trained CNN model and the CIFAR-10 dataset are not included in this repository.

To run the Streamlit application, the trained model file (`final_cnn_model.keras`) must be placed inside the `models` directory.

The CIFAR-10 dataset is required only if you want to reproduce the training and data exploration steps.


\## Running the Application



Navigate to the project root directory:



```bash

cd CIFAR10\_Image\_Classification

```



Run the Streamlit application:



```bash

streamlit run app/app.py

```



The application will open in your default web browser.



\## Technologies Used



\- Python

\- TensorFlow

\- Keras

\- NumPy

\- Pandas

\- Matplotlib

\- Streamlit

\- Jupyter Notebook



\## Conclusion



This project demonstrates the use of Convolutional Neural Networks for image classification using the CIFAR-10 dataset. The final model achieved 83.23% test accuracy and was integrated into an interactive Streamlit dashboard.

