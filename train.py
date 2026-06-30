import os
import numpy as np
import matplotlib.pyplot as plt
import cv2
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve

# Set random seed for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

def generate_synthetic_ct_slice(img_size=(64, 64), has_nodule=False):
    """
    Generates a synthetic 2D chest CT slice.
    Includes background, thoracic wall, spine, and lung cavities.
    If has_nodule=True, places a high-density nodule inside the lungs.
    """
    # Initialize black canvas
    img = np.zeros(img_size, dtype=np.float32)
    h, w = img_size
    center_y, center_x = h // 2, w // 2

    # Draw thoracic wall (large ellipse, dark grey)
    cv2.ellipse(img, (center_x, center_y), (int(w * 0.45), int(h * 0.4)), 0, 0, 360, 0.25, -1)

    # Draw spine/vertebra (small circle at the back)
    cv2.circle(img, (center_x, int(h * 0.85)), int(min(w, h) * 0.05), 0.7, -1)

    # Draw left and right lung lobes (darker cavities inside chest)
    # Left Lung
    cv2.ellipse(img, (int(w * 0.32), int(h * 0.45)), (int(w * 0.14), int(h * 0.22)), -10, 0, 360, 0.08, -1)
    # Right Lung
    cv2.ellipse(img, (int(w * 0.68), int(h * 0.45)), (int(w * 0.14), int(h * 0.22)), 10, 0, 360, 0.08, -1)

    # Ground truth mask for nodule (for verification/visualization)
    nodule_mask = np.zeros(img_size, dtype=np.float32)

    if has_nodule:
        # Choose which lung to place the nodule in (0 = Left, 1 = Right)
        lung_choice = np.random.choice([0, 1])
        
        # Define bounding areas inside the lung lobes for safe nodule placement
        if lung_choice == 0:
            # Left lung core
            nodule_x = int(np.random.uniform(w * 0.26, w * 0.38))
            nodule_y = int(np.random.uniform(h * 0.35, h * 0.55))
        else:
            # Right lung core
            nodule_x = int(np.random.uniform(w * 0.62, w * 0.74))
            nodule_y = int(np.random.uniform(h * 0.35, h * 0.55))

        # Nodule properties: small size, high density (simulating calcium/solid tissue)
        nodule_radius = int(np.random.uniform(min(w, h) * 0.03, min(w, h) * 0.06))
        nodule_intensity = float(np.random.uniform(0.75, 0.95))
        
        # Draw nodule onto the image and mask
        cv2.circle(img, (nodule_x, nodule_y), nodule_radius, nodule_intensity, -1)
        cv2.circle(nodule_mask, (nodule_x, nodule_y), nodule_radius, 1.0, -1)

    # Add Gaussian noise to simulate CT scanner artifact and texture
    noise = np.random.normal(0, 0.03, img_size).astype(np.float32)
    img = np.clip(img + noise, 0.0, 1.0)
    
    return img, nodule_mask

def create_dataset(num_samples=400, img_size=(64, 64), imbalance_ratio=0.25):
    """
    Creates a dataset of CT slices with synthetic class imbalance.
    imbalance_ratio: fraction of positive (nodule) cases.
    """
    X = []
    y = []
    masks = []
    
    num_positive = int(num_samples * imbalance_ratio)
    num_negative = num_samples - num_positive
    
    print(f"Generating synthetic dataset: {num_negative} Normal, {num_positive} Cancerous")
    
    # Generate negative (normal) cases
    for _ in range(num_negative):
        img, mask = generate_synthetic_ct_slice(img_size, has_nodule=False)
        X.append(img)
        y.append(0)
        masks.append(mask)
        
    # Generate positive (cancerous) cases
    for _ in range(num_positive):
        img, mask = generate_synthetic_ct_slice(img_size, has_nodule=True)
        X.append(img)
        y.append(1)
        masks.append(mask)
        
    X = np.array(X)[..., np.newaxis] # Shape (N, H, W, 1)
    y = np.array(y, dtype=np.float32)
    masks = np.array(masks)[..., np.newaxis]
    
    # Shuffle dataset
    indices = np.arange(num_samples)
    np.random.shuffle(indices)
    
    return X[indices], y[indices], masks[indices]

def build_model(input_shape=(64, 64, 1)):
    """
    Architects a lightweight deep CNN model with a ResNet-style shortcut block.
    Optimized for high-speed training on CPU.
    """
    inputs = layers.Input(shape=input_shape)
    
    # Initial Convolution Stage
    x = layers.Conv2D(16, (3, 3), padding="same", name="conv1_init")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x) # 32x32
    
    # Residual Block
    shortcut = layers.Conv2D(32, (1, 1), strides=(2, 2), padding="same")(x)
    
    x1 = layers.Conv2D(32, (3, 3), padding="same", name="res1_conv1")(x)
    x1 = layers.BatchNormalization()(x1)
    x1 = layers.Activation("relu")(x1)
    x1 = layers.Conv2D(32, (3, 3), padding="same", name="res1_conv2")(x1)
    x1 = layers.BatchNormalization()(x1)
    x1 = layers.MaxPooling2D((2, 2))(x1) # 16x16
    
    x = layers.add([x1, shortcut])
    x = layers.Activation("relu", name="last_conv_relu")(x) # Target for Grad-CAM
    
    # Classifier stage
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="predictions")(x)
    
    model = models.Model(inputs=inputs, outputs=outputs)
    return model

def compute_class_weights(y):
    """
    Computes class weights to handle class imbalance.
    """
    neg = np.sum(y == 0)
    pos = np.sum(y == 1)
    total = len(y)
    
    weight_for_0 = (1 / neg) * (total / 2.0)
    weight_for_1 = (1 / pos) * (total / 2.0)
    
    return {0: weight_for_0, 1: weight_for_1}

def get_gradcam_heatmap(img_array, model, last_conv_layer_name="last_conv_relu"):
    """
    Computes the Grad-CAM activation map for the binary classification model.
    """
    grad_model = models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer_name).output, model.get_layer("predictions").output]
    )
    
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        class_score = predictions[:, 0]
        
    grads = tape.gradient(class_score, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    
    heatmap = tf.maximum(heatmap, 0.0)
    max_val = tf.math.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val
        
    return heatmap.numpy()

def main():
    print("TensorFlow Version:", tf.__version__)
    
    # 1. Create Dataset (64x64 size for fast CPU execution)
    IMG_SIZE = (64, 64)
    X, y, masks = create_dataset(num_samples=500, img_size=IMG_SIZE, imbalance_ratio=0.20)
    
    # Train / Val / Test Split (70% Train, 15% Val, 15% Test)
    X_train_val, X_test, y_train_val, y_test, _, masks_test = train_test_split(
        X, y, masks, test_size=0.15, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.176, random_state=42, stratify=y_train_val
    )
    
    print(f"Train set: {X_train.shape[0]} samples")
    print(f"Val set:   {X_val.shape[0]} samples")
    print(f"Test set:  {X_test.shape[0]} samples")
    
    # Compute Class Weights to combat synthetic class imbalance
    class_weights = compute_class_weights(y_train)
    print(f"Computed Class Weights: {class_weights}")
    
    # 2. Build and Compile Model
    model = build_model(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 1))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
    )
    model.summary()
    
    # 3. Define Callbacks
    early_stopping = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True,
        verbose=1
    )
    lr_scheduler = callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1
    )
    
    # 4. Train Model (10 Epochs is fast and sufficient for simple synthetic dataset)
    print("\nStarting Model Training...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=10,
        batch_size=32,
        class_weight=class_weights,
        callbacks=[early_stopping, lr_scheduler],
        verbose=1
    )
    print("Training Completed.")
    
    # Save trained model weight/architecture
    model.save("lung_cancer_resnet_model.keras")
    print("Model saved to lung_cancer_resnet_model.keras")
    
    # 5. Evaluate Model
    print("\nEvaluating Model on Unseen Test Set...")
    test_loss, test_acc, test_auc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test AUC-ROC:  {test_auc:.4f}")
    
    # Predict and plot ROC-AUC
    y_pred_probs = model.predict(X_test)
    y_pred = (y_pred_probs > 0.5).astype(int).flatten()
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Normal (0)", "Nodule (1)"]))
    
    print("Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    # Plot Training History and ROC curve
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Loss plot
    axes[0].plot(history.history['loss'], label='Train Loss')
    axes[0].plot(history.history['val_loss'], label='Val Loss')
    axes[0].set_title('Loss History')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # AUC plot
    axes[1].plot(history.history['auc'], label='Train AUC')
    axes[1].plot(history.history['val_auc'], label='Val AUC')
    axes[1].set_title('AUC History')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('AUC')
    axes[1].legend()
    axes[1].grid(True)
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_probs)
    axes[2].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {test_auc:.2f})')
    axes[2].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    axes[2].set_xlim([0.0, 1.0])
    axes[2].set_ylim([0.0, 1.05])
    axes[2].set_xlabel('False Positive Rate')
    axes[2].set_ylabel('True Positive Rate')
    axes[2].set_title('Receiver Operating Characteristic (ROC)')
    axes[2].legend(loc="lower right")
    axes[2].grid(True)
    
    plt.tight_layout()
    plt.savefig("training_evaluation_plots.png")
    print("Evaluation plots saved to training_evaluation_plots.png")
    
    # 6. Interpretability: Run Grad-CAM on positive samples
    print("\nGenerating Grad-CAM visualization for diagnostic interpretability...")
    pos_indices = np.where(y_test == 1)[0]
    
    # Pick first 3 positive samples
    visualize_indices = pos_indices[:3]
    
    fig_gc, axes_gc = plt.subplots(3, 4, figsize=(16, 12))
    
    for i, idx in enumerate(visualize_indices):
        orig_img = X_test[idx] # (64, 64, 1)
        gt_mask = masks_test[idx] # (64, 64, 1)
        pred_prob = y_pred_probs[idx][0]
        
        # Reshape for model input
        input_tensor = np.expand_dims(orig_img, axis=0)
        
        # Calculate Grad-CAM
        heatmap = get_gradcam_heatmap(input_tensor, model, "last_conv_relu")
        
        # Resize heatmap to match image size
        heatmap_resized = cv2.resize(heatmap, (IMG_SIZE[1], IMG_SIZE[0]))
        
        # Apply colormap
        heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
        
        # Convert grayscale image to 3 channels for overlay
        orig_img_rgb = np.squeeze(orig_img)
        orig_img_rgb = np.stack([orig_img_rgb, orig_img_rgb, orig_img_rgb], axis=-1)
        
        # Overlay heatmap on original image
        overlay = cv2.addWeighted(np.uint8(255 * orig_img_rgb), 0.6, heatmap_color, 0.4, 0)
        
        # Plot Original
        axes_gc[i, 0].imshow(np.squeeze(orig_img), cmap='gray')
        axes_gc[i, 0].set_title(f"Original CT (Case #{idx})")
        axes_gc[i, 0].axis('off')
        
        # Plot Ground Truth Mask (highlighting nodule location)
        axes_gc[i, 1].imshow(np.squeeze(gt_mask), cmap='gray')
        axes_gc[i, 1].set_title("Nodule Ground Truth Location")
        axes_gc[i, 1].axis('off')
        
        # Plot Heatmap
        axes_gc[i, 2].imshow(heatmap_resized, cmap='jet')
        axes_gc[i, 2].set_title("Grad-CAM Heatmap")
        axes_gc[i, 2].axis('off')
        
        # Plot Overlay with prediction probability
        axes_gc[i, 3].imshow(overlay)
        axes_gc[i, 3].set_title(f"Overlay (Prob: {pred_prob:.2%})")
        axes_gc[i, 3].axis('off')
        
    plt.tight_layout()
    plt.savefig("gradcam_visualization.png")
    print("Grad-CAM visualizations saved to gradcam_visualization.png")
    print("All tasks completed successfully!")

if __name__ == "__main__":
    main()
