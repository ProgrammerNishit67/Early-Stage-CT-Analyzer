# Early-Stage CT Analyzer

An end-to-end deep learning diagnostic system designed to analyze chest CT-scan slices and screen for pulmonary nodules. The pipeline integrates custom deep convolutional networks, transfer learning, class-imbalance mitigation, and Grad-CAM interpretability to deliver highly accurate, clinically explainable predictions.

---

## 🌟 Features & Technical Highlights

* **ResNet-CNN Architecture**: Designed a custom Convolutional Neural Network (CNN) incorporating residual shortcut skip connections to extract hierarchical features from CT slices.
* **Explainable AI (Grad-CAM)**: Integrated Gradient-weighted Class Activation Mapping (Grad-CAM) to render activation heatmaps, providing localization of suspected nodules to radiologists.
* **Static Graph Compilation (`@tf.function`)**: Optimized model backpropagation tape using static graphs, reducing request latency to **~0.56 seconds** for seamless interactive execution.
* **Class Imbalance Mitigation**: Utilized inverse class frequencies to dynamically scale loss contributions, addressing dataset skew and minimizing false-negative rates.
* **Real-time Data Augmentation**: Configured spatial preprocessing transformations (rotation, flips, zoom) inside the model pipeline to enhance generalizability.

---

## 💻 Web Dashboard & Workspace

The project includes an interactive clinical dashboard served locally using **Flask** on localhost.

### UI Workspace Display:
* **Raw Chest CT Scan**: Grayscale cross-section rendering lung parenchyma and bone boundaries.
* **Nodule Ground Truth Mask**: Precise pixel annotation demarcating nodule physical position.
* **Grad-CAM Activation Map**: AI attention visualizer tracking the final convolutional layers.
* **Diagnostic Overlay**: Blended visualization showing nodule localization.

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have Python 3.10+ installed. Install the package dependencies:
```bash
pip install tensorflow-cpu scikit-learn scipy matplotlib opencv-python Flask
```

### 2. Model Training & Evaluation
To train the neural network, generate evaluation curves, and output static Grad-CAM plots:
```bash
python train.py
```
This saves the trained model to `lung_cancer_resnet_model.keras` and exports performance plots.

### 3. Running the Local Web Server
To launch the interactive dashboard:
```bash
python app.py
```
Then navigate to **http://127.0.0.1:5000** in your browser.
