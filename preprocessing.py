import cv2
import numpy as np

# Define standard color mapping for the 7 DeepGlobe Land Cover classes.
# The keys are RGB tuples, and the values are the corresponding integer class indices.
COLOR_TO_INDEX = {
    (0, 255, 255): 0,    # Cyan   -> Urban land
    (255, 255, 0): 1,    # Yellow -> Agriculture land
    (255, 0, 255): 2,    # Magenta-> Rangeland
    (0, 255, 0): 3,      # Green  -> Forest land
    (0, 0, 255): 4,      # Blue   -> Water
    (255, 255, 255): 5,  # White  -> Barren land
    (0, 0, 0): 6         # Black  -> Unknown
}

# The reverse mapping to reconstruct RGB images from predicted class index arrays.
INDEX_TO_COLOR = {
    0: (0, 255, 255),    # Urban land (Cyan)
    1: (255, 255, 0),    # Agriculture land (Yellow)
    2: (255, 0, 255),    # Rangeland (Magenta)
    3: (0, 255, 0),      # Forest land (Green)
    4: (0, 0, 255),      # Water (Blue)
    5: (255, 255, 255),  # Barren land (White)
    6: (0, 0, 0)         # Unknown (Black)
}


def load_image(image_path):
    """
    Loads a satellite image from the given file path and converts it from 
    BGR color space (OpenCV default) to RGB color space.
    
    Parameters:
        image_path (str): The file path to the satellite image.
        
    Returns:
        np.ndarray: The image as a NumPy array in RGB format.
    """
    # Load the image using OpenCV. By default, cv2 loads images in BGR format.
    image_bgr = cv2.imread(image_path)
    
    # Check if the image was successfully loaded
    if image_bgr is None:
        raise ValueError(f"Failed to load image from path: {image_path}")
        
    # Convert color format from BGR to RGB
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return image_rgb


def load_mask(mask_path):
    """
    Loads a segmentation mask image from the given file path.
    Like load_image, it converts the image from BGR to RGB.
    
    Parameters:
        mask_path (str): The file path to the mask image.
        
    Returns:
        np.ndarray: The mask as a NumPy array in RGB format.
    """
    # Load the mask using OpenCV
    mask_bgr = cv2.imread(mask_path)
    
    # Check if the mask was successfully loaded
    if mask_bgr is None:
        raise ValueError(f"Failed to load mask from path: {mask_path}")
        
    # Convert color format from BGR to RGB
    mask_rgb = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB)
    return mask_rgb


def resize_image_and_mask(image, mask, target_size=(512, 512)):
    """
    Resizes both the satellite image and its corresponding mask to the target size.
    
    Crucial Note for Beginners:
    - We use Bilinear Interpolation for the satellite image to keep transitions smooth.
    - We use Nearest-Neighbor Interpolation for the mask to avoid creating fake,
      interpolated color values that don't match any real class color.
      
    Parameters:
        image (np.ndarray): The input RGB satellite image.
        mask (np.ndarray): The input RGB mask.
        target_size (tuple): The target width and height as (width, height).
        
    Returns:
        tuple: (resized_image, resized_mask)
    """
    # Resize the image using Bilinear Interpolation
    resized_image = cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)
    
    # Resize the mask using Nearest-Neighbor Interpolation
    resized_mask = cv2.resize(mask, target_size, interpolation=cv2.INTER_NEAREST)
    
    return resized_image, resized_mask


def normalize_image(image):
    """
    Scales the pixel values of the image from range [0, 255] to [0.0, 1.0].
    This process is called scaling or normalization, and it helps the neural
    network train much faster and more stably.
    
    Parameters:
        image (np.ndarray): Input image with values from 0 to 255.
        
    Returns:
        np.ndarray: Normalized float32 image with values from 0.0 to 1.0.
    """
    # Convert the array datatype to float32 first
    float_image = image.astype(np.float32)
    
    # Divide all pixel values by 255.0 to scale them to the range [0.0, 1.0]
    normalized_image = float_image / 255.0
    return normalized_image


def rgb_to_class_indices(mask_rgb, color_mapping=COLOR_TO_INDEX):
    """
    Converts a 3-channel RGB mask into a single-channel 2D array of class index integers.
    For example, a pixel with color (0, 0, 255) will be converted to the index 4 (Water).
    
    Parameters:
        mask_rgb (np.ndarray): 3D array of shape [height, width, 3] representing the RGB mask.
        color_mapping (dict): Dictionary mapping RGB tuples to index integers.
        
    Returns:
        np.ndarray: 2D array of shape [height, width] containing class index values (0 to 6).
    """
    height, width, _ = mask_rgb.shape
    
    # Initialize a 2D array filled with class 6 (Unknown) as the default background class
    class_mask = np.full((height, width), fill_value=6, dtype=np.uint8)
    
    # Iterate through all standard class colors in the color mapping dictionary
    for rgb_color, class_index in color_mapping.items():
        # Create a boolean match map checking if each pixel matches the current RGB color
        # We check each channel: Red, Green, and Blue
        r_match = mask_rgb[:, :, 0] == rgb_color[0]
        g_match = mask_rgb[:, :, 1] == rgb_color[1]
        b_match = mask_rgb[:, :, 2] == rgb_color[2]
        
        # Combine the checks: a pixel matches only if all three channels match
        matching_pixels = r_match & g_match & b_match
        
        # Assign the integer class index to all matching pixels
        class_mask[matching_pixels] = class_index
        
    return class_mask


def class_indices_to_rgb(class_mask, index_to_color=INDEX_TO_COLOR):
    """
    Reconstructs an RGB image from a 2D class index mask.
    This is used to visualize predictions generated by the U-Net model.
    
    Parameters:
        class_mask (np.ndarray): 2D array of shape [height, width] of class indices.
        index_to_color (dict): Dictionary mapping index integers to RGB tuples.
        
    Returns:
        np.ndarray: 3D RGB array of shape [height, width, 3] representing the colored mask.
    """
    height, width = class_mask.shape
    
    # Initialize a 3D array of shape [height, width, 3] filled with black (0, 0, 0)
    rgb_mask = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Iterate through the dictionary to color the pixels based on class index
    for class_index, rgb_color in index_to_color.items():
        # Find pixels that belong to the current class index
        matching_pixels = class_mask == class_index
        
        # Assign the RGB color channels to these pixels
        rgb_mask[matching_pixels] = rgb_color
        
    return rgb_mask


def preprocess_image_mask_pair(image_path, mask_path, target_size=(512, 512)):
    """
    A coordinator function that handles the complete preprocessing pipeline 
    for a single satellite image and its corresponding mask.
    
    Steps:
      1. Loads the image and mask.
      2. Resizes both to target size.
      3. Normalizes the image values from 0-255 to 0.0-1.0.
      4. Converts the RGB mask into a single-channel class index mask.
      
    Parameters:
        image_path (str): File path to the satellite image.
        mask_path (str): File path to the mask image.
        target_size (tuple): Target dimensions for resizing.
        
    Returns:
        tuple: (normalized_image, class_index_mask)
    """
    # Step 1: Load image and mask
    image = load_image(image_path)
    mask = load_mask(mask_path)
    
    # Step 2: Resize both arrays
    resized_image, resized_mask = resize_image_and_mask(image, mask, target_size)
    
    # Step 3: Scale/normalize the image pixel values
    normalized_image = normalize_image(resized_image)
    
    # Step 4: Map the RGB mask to a single-channel class index mask
    class_index_mask = rgb_to_class_indices(resized_mask)
    
    return normalized_image, class_index_mask
