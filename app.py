import os
from flask import Flask, render_template, request, send_from_directory, redirect, url_for

# Import the existing verified backend functions
from predict import (
    load_trained_model,
    preprocess_input_image,
    predict_mask,
    colorize_mask,
    create_overlay,
    save_results
)
from analysis import analyze_mask
from change_detection import detect_change, display_change_map
from report_generator import generate_image_analysis_report, generate_change_detection_report

# ==========================================
# FLASK APP SETUP
# ==========================================
app = Flask(__name__)

# Ensure the upload and output directories exist
UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "outputs"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Load the trained model once at server startup to make predictions fast
print("Starting Flask Server: Loading U-Net model...")
model = load_trained_model()
if model is None:
    print("Warning: Trained model not found at startup. Please verify model.keras path.")

# ==========================================
# STATIC FILE SERVING ROUTES
# ==========================================
# Because uploads and outputs are stored outside the static folder,
# we create routes to serve these files to the web browser.

@app.route('/uploads/<filename>')
def serve_upload(filename):
    """Serves uploaded satellite images to the template."""
    return send_from_directory(UPLOAD_FOLDER, filename)


@app.route('/outputs/<filename>')
def serve_output(filename):
    """Serves predicted masks, overlays, and change maps to the template."""
    return send_from_directory(OUTPUT_FOLDER, filename)


# ==========================================
# APPLICATION ROUTING
# ==========================================

@app.route('/')
def index():
    """Renders the main dashboard homepage."""
    return render_template("index.html")


@app.route('/image-analysis', methods=['POST'])
def image_analysis():
    """
    POST route to handle single satellite image segmentation and analysis.
    """
    # 1. Error check: Verify file was uploaded
    if 'image' not in request.files or request.files['image'].filename == '':
        return "Error: No image file selected for analysis.", 400
        
    image_file = request.files['image']
    
    # 2. Save the uploaded file to uploads directory
    image_path = os.path.join(UPLOAD_FOLDER, "temp_analysis_input.jpg")
    image_file.save(image_path)
    
    # 3. Verify that model is loaded
    global model
    if model is None:
        # Retry loading model if it wasn't available at startup
        model = load_trained_model()
        if model is None:
            return "Error: Deep learning model is not loaded. Cannot run inference.", 500
            
    # 4. Step-by-step pipeline execution
    try:
        # A. Preprocess the image
        original_resized, preprocessed_image = preprocess_input_image(image_path)
        
        # B. Run inference to get 2D class indices
        class_index_mask = predict_mask(model, preprocessed_image)
        
        # C. Colorize and blend for visualization
        colored_mask = colorize_mask(class_index_mask)
        overlay = create_overlay(original_resized, colored_mask, alpha=0.6)
        
        # D. Save visual files to outputs directory
        save_results(original_resized, colored_mask, overlay)
        
        # E. Calculate class percentages
        stats = analyze_mask(class_index_mask)
        
        # F. Generate AI report using Gemini API
        report = generate_image_analysis_report(stats)
        
        # 5. Render index.html with analysis variables
        return render_template(
            "index.html",
            analysis_active=True,
            original_img=url_for('serve_output', filename='original_image.png'),
            mask_img=url_for('serve_output', filename='predicted_mask.png'),
            overlay_img=url_for('serve_output', filename='overlay.png'),
            stats=stats,
            report=report
        )
    except Exception as e:
        print(f"Exception during analysis: {e}")
        return f"Error during image analysis: {e}", 500


@app.route('/change-detection', methods=['POST'])
def change_detection():
    """
    POST route to handle comparative analysis of two images taken at different times.
    """
    # 1. Error check: Verify files and years exist
    if 'image_before' not in request.files or 'image_after' not in request.files:
        return "Error: Both satellite images are required for change detection.", 400
        
    file_before = request.files['image_before']
    file_after = request.files['image_after']
    
    year_before = request.form.get('year_before', 'Before')
    year_after = request.form.get('year_after', 'After')
    
    if file_before.filename == '' or file_after.filename == '':
        return "Error: Both files must be selected.", 400
        
    # 2. Save both uploaded files
    path_before = os.path.join(UPLOAD_FOLDER, "temp_change_before.jpg")
    path_after = os.path.join(UPLOAD_FOLDER, "temp_change_after.jpg")
    file_before.save(path_before)
    file_after.save(path_after)
    
    # 3. Verify model exists
    global model
    if model is None:
        model = load_trained_model()
        if model is None:
            return "Error: Deep learning model is not loaded. Cannot run inference.", 500
            
    # 4. Pipeline execution
    try:
        # A. Preprocess and predict for Image 1 (Before)
        orig_before, prep_before = preprocess_input_image(path_before)
        mask_before = predict_mask(model, prep_before)
        
        # B. Preprocess and predict for Image 2 (After)
        orig_after, prep_after = preprocess_input_image(path_after)
        mask_after = predict_mask(model, prep_after)
        # C. Compute comparative changes and binary change map
        changes, change_map = detect_change(mask_before, mask_after, year_before, year_after)
        
        # Colorize the masks using predict.py's colorizer for visualization
        color_mask_before = colorize_mask(mask_before)
        color_mask_after = colorize_mask(mask_after)
        
        # Save original images and colorized masks to OUTPUT_FOLDER (OpenCV expects BGR format)
        import cv2
        cv2.imwrite(os.path.join(OUTPUT_FOLDER, "change_before_original.png"), cv2.cvtColor(orig_before, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(OUTPUT_FOLDER, "change_after_original.png"), cv2.cvtColor(orig_after, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(OUTPUT_FOLDER, "change_before_mask.png"), cv2.cvtColor(color_mask_before, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(OUTPUT_FOLDER, "change_after_mask.png"), cv2.cvtColor(color_mask_after, cv2.COLOR_RGB2BGR))
        
        # D. Save the visual change map to disk
        map_filename = "change_map.png"
        map_output_path = os.path.join(OUTPUT_FOLDER, map_filename)
        display_change_map(
            change_map, 
            title=f"Land Cover Changes ({year_before} -> {year_after})", 
            output_path=map_output_path
        )
        
        # E. Query Gemini API for natural-language analysis
        report = generate_change_detection_report(changes, year_before, year_after)
        
        # 5. Render index.html with change detection variables
        return render_template(
            "index.html",
            change_active=True,
            image_before_orig=url_for('serve_output', filename='change_before_original.png'),
            image_after_orig=url_for('serve_output', filename='change_after_original.png'),
            mask_before_img=url_for('serve_output', filename='change_before_mask.png'),
            mask_after_img=url_for('serve_output', filename='change_after_mask.png'),
            change_map_img=url_for('serve_output', filename=map_filename),
            changes=changes,
            year_before=year_before,
            year_after=year_after,
            report=report
        )
    except Exception as e:
        print(f"Exception during change detection: {e}")
        return f"Error during change detection: {e}", 500


# ==========================================
# RUN THE APPLICATION
# ==========================================
if __name__ == "__main__":
    # Start the Flask development server
    app.run(debug=True, host="127.0.0.1", port=5000)
