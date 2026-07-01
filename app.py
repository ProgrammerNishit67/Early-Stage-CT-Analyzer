import os
import base64
import io
from datetime import datetime
import numpy as np
import cv2
import tensorflow as tf
from flask import Flask, jsonify, render_template, request, send_file
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch

app = Flask(__name__)

# Enable Cross-Origin Resource Sharing (CORS) manually to support direct HTML loading via file:// protocol
@app.after_request
def add_cors_headers(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    return response

# Constants
MODEL_PATH = "lung_cancer_resnet_model.keras"
IMG_SIZE = (64, 64)

# Load the pre-trained TensorFlow model and compile the Grad-CAM graph once
if os.path.exists(MODEL_PATH):
    print(f"Loading pre-trained model from {MODEL_PATH}...")
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully.")
    
    # Pre-build Grad-CAM model at startup
    print("Pre-building Grad-CAM model graph...")
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer("last_conv_relu").output, model.get_layer("predictions").output]
    )
    print("Grad-CAM model built.")
else:
    raise FileNotFoundError(f"Trained model not found at {MODEL_PATH}. Please run train.py first.")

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

    # Ground truth mask for nodule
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

        # Nodule properties: small size, high density
        nodule_radius = int(np.random.uniform(min(w, h) * 0.03, min(w, h) * 0.06))
        nodule_intensity = float(np.random.uniform(0.75, 0.95))
        
        # Draw nodule onto the image and mask
        cv2.circle(img, (nodule_x, nodule_y), nodule_radius, nodule_intensity, -1)
        cv2.circle(nodule_mask, (nodule_x, nodule_y), nodule_radius, 1.0, -1)

    # Add Gaussian noise
    noise = np.random.normal(0, 0.03, img_size).astype(np.float32)
    img = np.clip(img + noise, 0.0, 1.0)
    
    return img, nodule_mask

@tf.function
def get_gradcam_heatmap_static(img_array, grad_model):
    """
    Computes the Grad-CAM activation map compiled as a static graph using tf.function.
    This eliminates all eager execution overhead, reducing inference latency to milliseconds.
    """
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        class_score = predictions[:, 0]
        
    grads = tape.gradient(class_score, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    conv_outputs_squeezed = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs_squeezed * pooled_grads, axis=-1)
    
    heatmap = tf.maximum(heatmap, 0.0)
    max_val = tf.math.reduce_max(heatmap)
    
    heatmap_norm = tf.cond(
        max_val > 0,
        lambda: heatmap / max_val,
        lambda: heatmap
    )
    return heatmap_norm

def array_to_base64_png(img_array, is_color=False):
    """
    Converts a NumPy array into a base64-encoded PNG image string.
    """
    if img_array.dtype == np.float32:
        img_uint8 = np.uint8(255 * img_array)
    else:
        img_uint8 = img_array
        
    if is_color:
        img_bgr = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR)
    else:
        img_bgr = img_uint8
        
    _, buffer = cv2.imencode('.png', img_bgr)
    return base64.b64encode(buffer).decode('utf-8')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/predict', methods=['GET'])
def predict():
    # Parse query parameters for selection mode
    mode = request.args.get('mode', 'random')
    if mode == 'force_nodule':
        has_nodule = True
    elif mode == 'force_normal':
        has_nodule = False
    else:
        has_nodule = bool(np.random.choice([True, False]))

    # 1. Generate Synthetic CT Scan
    img, mask = generate_synthetic_ct_slice(img_size=IMG_SIZE, has_nodule=has_nodule)
    
    # 2. Reshape and Predict
    input_tensor = tf.convert_to_tensor(np.expand_dims(np.expand_dims(img, axis=0), axis=-1), dtype=tf.float32)
    pred_prob = float(model(input_tensor, training=False)[0][0])
    
    # 3. Generate Grad-CAM Heatmap using the compiled static graph function
    heatmap = get_gradcam_heatmap_static(input_tensor, grad_model).numpy()
    
    # Resize heatmap to match image size
    heatmap_resized = cv2.resize(heatmap, (IMG_SIZE[1], IMG_SIZE[0]))
    
    # Apply JET Colormap
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    
    # Convert original grayscale to RGB for overlay blending
    orig_img_rgb = np.stack([img, img, img], axis=-1)
    
    # Blend overlay
    overlay = cv2.addWeighted(np.uint8(255 * orig_img_rgb), 0.6, heatmap_color, 0.4, 0)
    
    # 4. Encode images to base64
    original_b64 = array_to_base64_png(img)
    mask_b64 = array_to_base64_png(mask)
    heatmap_b64 = array_to_base64_png(heatmap_resized)
    overlay_b64 = array_to_base64_png(overlay, is_color=True)
    
    return jsonify({
        "status": "success",
        "has_nodule": has_nodule,
        "probability": pred_prob,
        "original": original_b64,
        "mask": mask_b64,
        "heatmap": heatmap_b64,
        "overlay": overlay_b64
    })

@app.route('/api/predict_upload', methods=['POST'])
def predict_upload():
    if 'file' not in request.files:
        return jsonify({"status": "error", "message": "No file part in the request"}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({"status": "error", "message": "No file selected for uploading"}), 400
    
    try:
        # Read file stream
        file_bytes = file.read()
        np_arr = np.frombuffer(file_bytes, np.uint8)
        img_raw = cv2.imdecode(np_arr, cv2.IMREAD_GRAYSCALE)
        
        if img_raw is None:
            return jsonify({"status": "error", "message": "Uploaded file is not a valid image"}), 400
            
        # Resize image to IMG_SIZE (64, 64)
        img_resized = cv2.resize(img_raw, IMG_SIZE, interpolation=cv2.INTER_AREA)
        
        # Normalize image to [0.0, 1.0]
        img_normalized = img_resized.astype(np.float32) / 255.0
        
        # Reshape and predict
        input_tensor = tf.convert_to_tensor(np.expand_dims(np.expand_dims(img_normalized, axis=0), axis=-1), dtype=tf.float32)
        pred_prob = float(model(input_tensor, training=False)[0][0])
        
        # Generate Grad-CAM Heatmap using the compiled static graph function
        heatmap = get_gradcam_heatmap_static(input_tensor, grad_model).numpy()
        
        # Resize heatmap to match image size
        heatmap_resized = cv2.resize(heatmap, (IMG_SIZE[1], IMG_SIZE[0]))
        
        # Apply JET Colormap
        heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
        
        # Convert original grayscale to RGB for overlay blending
        orig_img_rgb = np.stack([img_normalized, img_normalized, img_normalized], axis=-1)
        
        # Blend overlay
        overlay = cv2.addWeighted(np.uint8(255 * orig_img_rgb), 0.6, heatmap_color, 0.4, 0)
        
        # Encode images to base64
        original_b64 = array_to_base64_png(img_normalized)
        
        # Generate an empty mask since we don't have a ground truth clinical annotation for uploaded files
        mask_empty = np.zeros(IMG_SIZE, dtype=np.float32)
        mask_b64 = array_to_base64_png(mask_empty)
        
        heatmap_b64 = array_to_base64_png(heatmap_resized)
        overlay_b64 = array_to_base64_png(overlay, is_color=True)
        
        return jsonify({
            "status": "success",
            "has_nodule": None,
            "probability": pred_prob,
            "original": original_b64,
            "mask": mask_b64,
            "heatmap": heatmap_b64,
            "overlay": overlay_b64,
            "is_upload": True
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/api/export_pdf', methods=['POST'])
def export_pdf():
    data = request.json
    if not data:
        return jsonify({"status": "error", "message": "No data provided"}), 400
        
    try:
        patient_name = data.get('patient_name', 'N/A')
        patient_id = data.get('patient_id', 'N/A')
        notes = data.get('notes', 'N/A')
        probability = float(data.get('probability', 0.0))
        threshold = float(data.get('threshold', 0.50))
        original_b64 = data.get('original', '')
        overlay_b64 = data.get('overlay', '')
        
        # Decode base64 images
        if original_b64.startswith("data:"): # strip data URI prefix if present
            original_b64 = original_b64.split(",")[1]
        if overlay_b64.startswith("data:"):
            overlay_b64 = overlay_b64.split(",")[1]
            
        original_bytes = base64.b64decode(original_b64)
        overlay_bytes = base64.b64decode(overlay_b64)
        
        # Build PDF in memory
        pdf_buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            pdf_buffer,
            pagesize=letter,
            rightMargin=40,
            leftMargin=40,
            topMargin=40,
            bottomMargin=40
        )
        story = []
        styles = getSampleStyleSheet()
        
        # Custom styles
        title_style = ParagraphStyle(
            'TitleStyle',
            parent=styles['Heading1'],
            fontName='Helvetica-Bold',
            fontSize=22,
            leading=26,
            textColor=colors.HexColor('#0b0d13'),
            spaceAfter=5
        )
        subtitle_style = ParagraphStyle(
            'SubtitleStyle',
            parent=styles['Normal'],
            fontName='Helvetica-Bold',
            fontSize=10,
            leading=12,
            textColor=colors.HexColor('#3b82f6'),
            spaceAfter=20
        )
        h2_style = ParagraphStyle(
            'H2Style',
            parent=styles['Heading2'],
            fontName='Helvetica-Bold',
            fontSize=12,
            leading=16,
            textColor=colors.HexColor('#1e293b'),
            spaceBefore=12,
            spaceAfter=8,
            keepWithNext=True
        )
        text_style = ParagraphStyle(
            'TextStyle',
            parent=styles['Normal'],
            fontName='Helvetica',
            fontSize=9.5,
            leading=14,
            textColor=colors.HexColor('#334155')
        )
        notes_style = ParagraphStyle(
            'NotesStyle',
            parent=styles['Normal'],
            fontName='Helvetica-Oblique',
            fontSize=9.5,
            leading=14,
            textColor=colors.HexColor('#475569')
        )
        
        # Header block
        story.append(Paragraph("PULMONA-AI // CLINICAL DIAGNOSTIC REPORT", title_style))
        story.append(Paragraph("EARLY-STAGE CT PULMONARY NODULE DETECTION PIPELINE", subtitle_style))
        story.append(Spacer(1, 10))
        
        # Patient Meta Table
        date_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        meta_data = [
            [Paragraph("<b>Patient Name:</b>", text_style), Paragraph(patient_name, text_style),
             Paragraph("<b>Analysis Date:</b>", text_style), Paragraph(date_str, text_style)],
            [Paragraph("<b>Patient ID (MRN):</b>", text_style), Paragraph(patient_id, text_style),
             Paragraph("<b>Report ID:</b>", text_style), Paragraph(f"PUL-{patient_id}-{datetime.now().strftime('%Y%m%d')}", text_style)]
        ]
        
        meta_table = Table(meta_data, colWidths=[110, 150, 100, 160])
        meta_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#f8fafc')),
            ('ALIGN', (0,0), (-1,-1), 'LEFT'),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#e2e8f0')),
            ('PADDING', (0,0), (-1,-1), 6),
        ]))
        story.append(meta_table)
        story.append(Spacer(1, 15))
        
        # Diagnostics Table
        prob_pct = f"{probability * 100:.1f}%"
        thresh_pct = f"{threshold * 100:.0f}%"
        is_suspicious = probability >= threshold
        
        decision_text = "<b>FLAGGED FOR CLINICAL REVIEW</b>" if is_suspicious else "<b>PASSED (NO ONCOLOGICAL MASS)</b>"
        decision_color = colors.HexColor('#ef4444') if is_suspicious else colors.HexColor('#10b981')
        
        decision_style = ParagraphStyle(
            'DecisionStyle',
            parent=text_style,
            textColor=decision_color,
            fontName='Helvetica-Bold'
        )
        
        metrics_data = [
            [Paragraph("<b>Malignancy Score:</b>", text_style), Paragraph(prob_pct, text_style)],
            [Paragraph("<b>Detection Threshold:</b>", text_style), Paragraph(thresh_pct, text_style)],
            [Paragraph("<b>Pathology Classification:</b>", text_style), Paragraph(decision_text, decision_style)]
        ]
        
        metrics_table = Table(metrics_data, colWidths=[150, 370])
        metrics_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (0,-1), colors.HexColor('#f1f5f9')),
            ('ALIGN', (0,0), (-1,-1), 'LEFT'),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cbd5e1')),
            ('PADDING', (0,0), (-1,-1), 6),
        ]))
        story.append(Paragraph("Diagnostic Summary", h2_style))
        story.append(metrics_table)
        story.append(Spacer(1, 15))
        
        # Side-by-side Images Table
        img_size = 2.4 * inch
        original_img = Image(io.BytesIO(original_bytes), width=img_size, height=img_size)
        overlay_img = Image(io.BytesIO(overlay_bytes), width=img_size, height=img_size)
        
        img_data = [
            [original_img, overlay_img],
            [Paragraph("<font color='#64748b'><b>A: Original Chest CT Scan</b></font>", text_style),
             Paragraph("<font color='#64748b'><b>B: Grad-CAM Explainability Overlay</b></font>", text_style)]
        ]
        img_table = Table(img_data, colWidths=[260, 260])
        img_table.setStyle(TableStyle([
            ('ALIGN', (0,0), (-1,-1), 'CENTER'),
            ('VALIGN', (0,0), (-1,-1), 'TOP'),
            ('PADDING', (0,0), (-1,-1), 4),
        ]))
        
        story.append(Paragraph("Explainable AI (XAI) Visualizations", h2_style))
        story.append(img_table)
        story.append(Spacer(1, 15))
        
        # Radiologist Notes section
        story.append(Paragraph("Radiologist & Clinician Notes", h2_style))
        notes_data = [
            [Paragraph(notes.replace('\n', '<br/>'), notes_style)]
        ]
        notes_table = Table(notes_data, colWidths=[520])
        notes_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#f8fafc')),
            ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#cbd5e1')),
            ('PADDING', (0,0), (-1,-1), 10),
            ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ]))
        story.append(notes_table)
        story.append(Spacer(1, 20))
        
        # Signature block
        sig_data = [
            [Paragraph("________________________________________", text_style),
             Paragraph("___________________________", text_style)],
            [Paragraph("<b>Reporting Radiologist Signature</b>", text_style),
             Paragraph("<b>Date / Time</b>", text_style)]
        ]
        sig_table = Table(sig_data, colWidths=[300, 220])
        sig_table.setStyle(TableStyle([
            ('ALIGN', (0,0), (-1,-1), 'LEFT'),
            ('PADDING', (0,0), (-1,-1), 2),
        ]))
        story.append(sig_table)
        
        # Build Document
        doc.build(story)
        pdf_buffer.seek(0)
        
        return send_file(
            pdf_buffer,
            download_name=f"pulmona_report_{patient_id}.pdf",
            mimetype="application/pdf",
            as_attachment=True
        )
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == '__main__':
    # Start on localhost:5000
    app.run(host='127.0.0.1', port=5000, debug=False)
