# Lung Cancer Detection Using Deep Learning: End-to-End Diagnostic Pipeline

## Project Synopsis
Developed an end-to-end deep learning diagnostic system designed to analyze chest CT-scan slices and screen for pulmonary nodules. The pipeline integrates custom deep convolutional networks, transfer learning, class-imbalance mitigation, and Grad-CAM interpretability to deliver highly accurate, clinically explainable predictions that assist medical professionals in early-stage lung cancer detection.

---

## Technical Accomplishments & Impact

* **Architected a Deep Learning Pipeline**: Developed and deployed a high-performance computer vision pipeline using Python, TensorFlow, and Keras to detect early-stage pulmonary nodules from high-resolution medical imaging data.
* **Engineered Robust Residual Architectures**: Designed a custom Convolutional Neural Network (CNN) incorporating ResNet-style residual shortcut connections, mitigating vanishing gradients and enabling effective feature extraction across deep spatial hierarchies.
* **Implemented Clinical Explainability (Grad-CAM)**: Integrated Gradient-weighted Class Activation Mapping (Grad-CAM) to render high-resolution activation heatmaps of the model’s final convolutional layers. This transparent, medical-grade interpretability validates the model's decision-making process by showing exact localization of suspected nodules to radiologists.
* **Mitigated Class Imbalance**: Addressed severe medical dataset skew (underrepresented positive nodule classes) by designing a dynamic loss-weighting scheme and class-weighted optimization, significantly boosting model sensitivity (recall) and reducing critical false negatives.
* **Optimized Model Generalization**: Implemented real-time image augmentation (including random flips, rotations, and spatial zooming) inside the TensorFlow preprocessing layers, preventing overfitting on restricted clinical samples and ensuring model robustness across varying scanner parameters.
* **Streamlined Training and Hyperparameters**: Configured dynamic learning rate schedules (ReduceLROnPlateau) and validation-driven early termination (EarlyStopping) to minimize training times, stabilize loss convergence, and maximize the area under the ROC curve (AUC-ROC).
* **Delivered Actionable Clinical Utility**: Developed visualization matrices, ROC curves, and prediction confidence intervals to translate raw deep learning outputs into actionable, quantitative risk indicators for clinical decision-making.

---

## Detailed ML System Architecture

### 1. Data Engineering & Augmentation Pipeline
To maximize generalization across heterogeneous scanner models and patient cohorts, the ingestion pipeline implements real-time spatial transformations:
* **Stochastic Augmentations**: Real-time 2D rotations (up to $10^\circ$), scaling/zooming ($10\%$), and bilateral flips.
* **Normalization**: Custom intensity scaling and clipping to handle diverse CT scanner HU (Hounsfield Unit) density ranges.

### 2. Deep Convolutional Network with Residual Blocks
To address the complexity of subtle nodule structures in lung parenchyma, the architecture utilizes a hybrid residual approach:
* **Feature Extraction**: Successive Conv2D blocks with Batch Normalization and ReLU activations.
* **Residual Connections**: Skip-connections bypass convolutional layers to allow direct gradient flow, preventing performance degradation and accelerating convergence.
* **Global Pooling**: A Global Average Pooling (GAP) layer replaces traditional dense flattening, dramatically reducing model parameter count and preventing spatial-overfitting.

### 3. Training & Optimization Strategy
* **Objective Function**: Binary Cross-Entropy optimized with the Adam algorithm.
* **Imbalance Correction**: 
  $$\text{Weight}_{c} = \frac{N_{\text{samples}}}{N_{\text{classes}} \times N_{c}}$$
  This ensures the minority class (nodules) contributes proportionally to the loss updates.
* **Convergence Callbacks**: Early Stopping monitors validation loss with a patience of 5 epochs, restoring optimal weights.

### 4. Grad-CAM Interpretability Engine
Ensures clinical confidence by computing:
1. The gradients of the binary target class score $y^c$ with respect to the feature map activations $A^k$ of the final convolutional layer.
2. The neuron importance weights $\alpha_k^c$ via global average pooling:
   $$\alpha_k^c = \frac{1}{Z} \sum_{i} \sum_{j} \frac{\partial y^c}{\partial A_{i, j}^k}$$
3. A weighted combination of forward activation maps followed by a ReLU operation:
   $$L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_{k} \alpha_k^c A^k\right)$$
4. Overlaying the resulting localized heatmap on the original CT scan to pinpoint clinical regions of interest (ROI).
