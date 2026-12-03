\# Breast Cancer Detection



An experimental deep learning application for mammography image classification using TensorFlow and MobileNetV2.



\## Overview



This research project explores deep learning techniques for classifying mammography images into two categories:



\- Benign

\- Malignant



It provides a web interface built with Streamlit, allowing users to upload an image and view the model's prediction.



\*\*Important:\*\* This is an experimental research prototype, not a certified medical device. It must not be used for medical diagnosis, screening, or treatment decisions.



\## Features



\- MobileNetV2 transfer learning architecture

\- Mammography image classification

\- Image resizing and preprocessing

\- 224 × 224 input resolution

\- Streamlit web interface

\- Prediction probability visualization

\- Configurable classification threshold

\- Processed image preview



\## Technology Stack



\- Python

\- TensorFlow / Keras

\- MobileNetV2

\- NumPy

\- Pillow

\- Streamlit

\- Scikit-learn

\- pydicom

\- OpenCV



\## Project Structure



```text

BreastCancerDetection/

├── app.py

├── requirements.txt

├── README.md

├── .gitignore

└── results\_mobilenet\_transfer/

&#x20;   └── best\_mobilenet\_transfer.keras

```



\## Installation



\### 1. Clone the repository



```bash

git clone https://github.com/YOUR\_USERNAME/BreastCancerDetection.git

cd BreastCancerDetection

```



\### 2. Create a virtual environment



```bash

python -m venv .venv

```



\### 3. Activate the environment on Windows



```powershell

.venv\\Scripts\\Activate.ps1

```



\### 4. Install dependencies



```bash

python -m pip install --upgrade pip

pip install -r requirements.txt

```



\## Run the Application



```bash

streamlit run app.py

```



Open the local URL displayed in the terminal.



\## Model Information



\- Architecture: MobileNetV2

\- Learning approach: Transfer Learning

\- Input dimensions: 224 × 224 pixels

\- Input channels: RGB

\- Output: Binary classification probability

\- Classification threshold: 0.453



The application expects the trained model at:



```text

results\_mobilenet\_transfer/best\_mobilenet\_transfer.keras

```



\## Supported Image Formats



The current web interface accepts:



\- PNG

\- JPG

\- JPEG



DICOM files are not currently supported by the web interface.



\## Dataset



This research project uses mammography data from the CBIS-DDSM collection.



The dataset is not included in this repository. Users must obtain the dataset from its official source and comply with its applicable access and usage terms.



\## Research Disclaimer



This software is provided for educational and research purposes only.



\- Model predictions are not medical diagnoses.

\- Predictions may be incorrect.

\- The model has not been clinically validated.

\- Do not use this software to make patient-care decisions.

\- Consult qualified healthcare professionals for medical assessment.



\## License



No open-source license has been added yet. All rights remain with their respective owners unless a license is specified.
