import os
import glob
import cv2

# Define target dimensions for resizing
TARGET_SIZE = (256, 256)

# Source and destination root directories
SRC_ROOT = "data"
DST_ROOT = "data_resized"

# The subdirectories inside our dataset
SUBDIRS = ["train", "validation_set(mask)", "test"]

def preprocess_and_resize_dataset():
    """
    Main function to resize the entire dataset offline from the original size to 256x256.
    It reads from the 'data' directory and saves the resized files into 'data_resized'.
    """
    print("Starting offline dataset resizing...")
    
    # Iterate through each dataset subdirectory
    for subdir in SUBDIRS:
        src_dir = os.path.join(SRC_ROOT, subdir)
        dst_dir = os.path.join(DST_ROOT, subdir)
        
        # Verify if source directory exists
        if not os.path.isdir(src_dir):
            print(f"Warning: Source directory '{src_dir}' not found. Skipping.")
            continue
            
        # Create matching destination directory if it doesn't exist
        os.makedirs(dst_dir, exist_ok=True)
        print(f"\nProcessing folder: {src_dir} -> {dst_dir}")
        
        # Find all files in the current subdirectory
        # This will match both .jpg and .png images
        file_paths = glob.glob(os.path.join(src_dir, "*"))
        total_files = len(file_paths)
        print(f"Found {total_files} files in '{subdir}'.")
        
        processed_count = 0
        
        for file_path in file_paths:
            file_name = os.path.basename(file_path)
            dst_file_path = os.path.join(dst_dir, file_name)
            
            # Load the image using OpenCV (BGR format by default)
            img = cv2.imread(file_path)
            
            if img is None:
                print(f"Warning: Failed to load file: {file_path}. Skipping.")
                continue
                
            # Determine if this file is a mask or a satellite image
            # Mask files are named '*_mask.png' and contain discrete class labels
            if file_name.endswith("_mask.png"):
                # Use Nearest-Neighbor interpolation for masks to preserve class labels
                resized_img = cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_NEAREST)
            else:
                # Use Bilinear interpolation for RGB satellite images to keep transitions smooth
                resized_img = cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_LINEAR)
                
            # Save the resized image back to disk
            cv2.imwrite(dst_file_path, resized_img)
            
            processed_count += 1
            if processed_count % 50 == 0:
                print(f"Processed {processed_count}/{total_files} files...")
                
        print(f"Finished processing folder '{subdir}'. Resized {processed_count} files.")

if __name__ == "__main__":
    preprocess_and_resize_dataset()
