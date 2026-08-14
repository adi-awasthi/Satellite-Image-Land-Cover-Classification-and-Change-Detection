import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

# Import preprocessing helpers we already built
from preprocessing import load_image, normalize_image, class_indices_to_rgb

# ==========================================
# CONFIGURATION VARIABLES
# ==========================================
MODEL_PATH = os.path.join("trained_model", "unet_model.keras")
OUTPUT_DIR = "outputs"
IMAGE_SIZE = (512, 512)


# ==========================================
# INFERENCE PIPELINE FUNCTIONS
# ==========================================
def load_trained_model(model_path=MODEL_PATH):
    """
    Checks if the model file exists and loads it.
    
    Parameters:
        model_path (str): Path to the saved Keras model file.
        
    Returns:
        tf.keras.Model: The loaded model object, or None if not found.
    """
    print("Step 1: Checking and loading the trained model...")
    
    # Error Handling: Check if model file exists on disk
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at: {model_path}")
        print("Please train the model first by running train.py.")
        return None
        
    # Load the Keras model
    try:
        model = tf.keras.models.load_model(model_path)
        print("-> Model loaded successfully!")
        return model
    except Exception as e:
        print(f"Error: Failed to load model. Details: {e}")
        return None


def preprocess_input_image(image_path, target_size=IMAGE_SIZE):
    """
    Loads and prepares a satellite image for model prediction.
    It reuses the verified functions from preprocessing.py.
    
    Parameters:
        image_path (str): File path to the input satellite image.
        target_size (tuple): Target dimensions for resizing.
        
    Returns:
        tuple: (original_resized_image, normalized_image_for_model)
    """
    print("\nStep 2: Loading and preprocessing the input image...")
    
    # Error Handling: Check if input image exists
    if not os.path.exists(image_path):
        print(f"Error: Input image file not found at: {image_path}")
        return None, None
        
    # Load the image using our existing BGR-to-RGB loader
    original_image = load_image(image_path)
    
    # Resize the image to standard size (256x256) using Bilinear interpolation
    original_resized = cv2.resize(original_image, target_size, interpolation=cv2.INTER_LINEAR)
    
    # Normalize the pixel values from range [0, 255] to [0.0, 1.0]
    normalized_image = normalize_image(original_resized)
    
    print("-> Image preprocessed successfully.")
    return original_resized, normalized_image


def predict_mask(model, preprocessed_image):
    """
    Runs inference on the preprocessed image and returns a 2D class-index mask.
    
    Parameters:
        model (tf.keras.Model): The loaded model.
        preprocessed_image (np.ndarray): The normalized 256x256x3 image.
        
    Returns:
        np.ndarray: A 2D array of shape [256, 256] with class indices (0 to 6).
    """
    print("\nStep 3: Predicting land-cover segmentation mask...")
    
    # TensorFlow models expect inputs in batches (batch_size, height, width, channels).
    # Since we are predicting on a single image, we expand its dimensions to make it (1, 256, 256, 3).
    input_batch = np.expand_dims(preprocessed_image, axis=0)
    
    # Perform the forward pass prediction
    # model.predict returns class probabilities of shape (1, 256, 256, 7)
    predictions = model.predict(input_batch, verbose=0)
    
    # Remove the batch dimension to get (256, 256, 7)
    prediction_probabilities = np.squeeze(predictions, axis=0)
    
    # Use argmax along the last axis to pick the class index with the highest probability for each pixel
    # This transforms the (256, 256, 7) probability tensor into a (256, 256) index matrix
    class_index_mask = np.argmax(prediction_probabilities, axis=-1)
    
    print("-> Prediction finished.")
    return class_index_mask


def colorize_mask(class_mask):
    """
    Converts the 2D class index mask (0-6 values) into a colored 3-channel RGB image.
    It reuses the index-to-color mapper from preprocessing.py.
    
    Parameters:
        class_mask (np.ndarray): 2D array of class indices.
        
    Returns:
        np.ndarray: Colored RGB mask.
    """
    print("\nStep 4: Colorizing the predicted mask indices...")
    # Map class integers back to DeepGlobe RGB colors
    colored_mask = class_indices_to_rgb(class_mask)
    return colored_mask


def create_overlay(original_image, colored_mask, alpha=0.5):
    """
    Blends the original satellite image and the colored segmentation mask.
    
    Parameters:
        original_image (np.ndarray): The resized RGB satellite image.
        colored_mask (np.ndarray): The colored RGB mask.
        alpha (float): The transparency of the original image (0.0 to 1.0).
        
    Returns:
        np.ndarray: The blended RGB overlay image.
    """
    print("\nStep 5: Blending original image and colored mask to create overlay...")
    
    # Compute beta (transparency of the colored mask)
    beta = 1.0 - alpha
    
    # Blend images using weighted addition: output = (image1 * alpha) + (image2 * beta) + gamma
    overlay = cv2.addWeighted(original_image, alpha, colored_mask, beta, 0)
    return overlay


def save_results(original_image, colored_mask, overlay, output_dir=OUTPUT_DIR):
    """
    Saves the original image, colored mask, and overlay images into the outputs folder.
    Note: OpenCV uses BGR, so we must convert our RGB arrays to BGR before writing to disk.
    
    Parameters:
        original_image (np.ndarray): RGB original resized image.
        colored_mask (np.ndarray): RGB colored mask.
        overlay (np.ndarray): RGB overlay.
        output_dir (str): Folder path to save the output files.
    """
    print(f"\nStep 6: Saving outputs to directory: '{output_dir}'...")
    
    # Create the directory if it does not exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Convert RGB to BGR for OpenCV file writing
    original_bgr = cv2.cvtColor(original_image, cv2.COLOR_RGB2BGR)
    mask_bgr = cv2.cvtColor(colored_mask, cv2.COLOR_RGB2BGR)
    overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    
    # Define file paths
    orig_path = os.path.join(output_dir, "original_image.png")
    mask_path = os.path.join(output_dir, "predicted_mask.png")
    over_path = os.path.join(output_dir, "overlay.png")
    
    # Write the files to disk
    cv2.imwrite(orig_path, original_bgr)
    cv2.imwrite(mask_path, mask_bgr)
    cv2.imwrite(over_path, overlay_bgr)
    
    print(f"-> Successfully saved files:\n   - {orig_path}\n   - {mask_path}\n   - {over_path}")


def display_visualizations(original, mask, overlay):
    """
    Plots the three output images side-by-side using Matplotlib.
    """
    print("\nStep 7: Plotting visualizations...")
    plt.figure(figsize=(15, 5))
    
    # 1. Original Image
    plt.subplot(1, 3, 1)
    plt.imshow(original)
    plt.title("Original Satellite Image")
    plt.axis("off")
    
    # 2. Predicted Mask
    plt.subplot(1, 3, 2)
    plt.imshow(mask)
    plt.title("Predicted Land Cover Mask")
    plt.axis("off")
    
    # 3. Overlay Image
    plt.subplot(1, 3, 3)
    plt.imshow(overlay)
    plt.title("Visual Segmentation Overlay")
    plt.axis("off")
    
    plt.tight_layout()
    # Save the matplotlib plot as an image in outputs/
    plot_path = os.path.join(OUTPUT_DIR, "comparison_plot.png")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plt.savefig(plot_path)
    print(f"-> Successfully saved comparison plot to: {plot_path}")
    plt.show()


# ==========================================
# MAIN EXECUTION BLOCK
# ==========================================
def run_inference(image_path):
    """
    Runs the complete inference flow.
    """
    # 1. Load the model
    model = load_trained_model()
    if model is None:
        return
        
    # 2. Load and preprocess the image
    original_resized, preprocessed_image = preprocess_input_image(image_path)
    if preprocessed_image is None:
        return
        
    # 3. Run predictions
    class_index_mask = predict_mask(model, preprocessed_image)
    
    # 4. Colorize predictions
    colored_mask = colorize_mask(class_index_mask)
    
    # 5. Build overlay
    overlay = create_overlay(original_resized, colored_mask, alpha=0.6)
    
    # 6. Save results to disk
    save_results(original_resized, colored_mask, overlay)
    
    # 7. Display charts
    display_visualizations(original_resized, colored_mask, overlay)


if __name__ == "__main__":
    # Test path - Pick a test image from our data_resized/test folder
    sample_test_image = os.path.join("data_resized", "test", "103215_sat.jpg")
    
    print("==================================================")
    print("AI SATELLITE IMAGE ANALYSIS - INFERENCE DEMO")
    print("==================================================")
    run_inference(sample_test_image)
