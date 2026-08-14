import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

# Import the modules we already built
from preprocessing import preprocess_image_mask_pair
from model import build_unet

# ==========================================
# CONFIGURATION VARIABLES
# ==========================================
# These constants define the training settings and directories.
# Keeping them in one place makes it easy to adjust them later.
TRAIN_DIR = "/kaggle/input/datasets/adityaawasthiiitb/deep-globe-dataset/deep_globe_dataset/train"
VAL_DIR = "/kaggle/input/datasets/adityaawasthiiitb/deep-globe-dataset/deep_globe_dataset/validation_set(mask)"


BATCH_SIZE = 16  # Note: If Kaggle GPU runs out of memory, reduce this back to 8
EPOCHS = 60
IMAGE_SIZE = (256, 256)
NUM_CLASSES = 7
LEARNING_RATE = 0.001
MODEL_SAVE_PATH = os.path.join("trained_model", "unet_model_no_mixed_precision.keras")




# ==========================================
# DATASET HELPER FUNCTIONS
# ==========================================
def get_image_mask_pairs(directory):
    """
    Finds all satellite images in the given directory and pairs them with 
    their corresponding segmentation masks.
    
    Parameters:
        directory (str): The folder to search (e.g., 'data/train').
        
    Returns:
        tuple: (list of image paths, list of corresponding mask paths)
    """
    # Look for files ending with '_sat.jpg'
    sat_pattern = os.path.join(directory, "*_sat.jpg")
    sat_images = glob.glob(sat_pattern)
    
    # Sort them to maintain a consistent order
    sat_images.sort()
    
    image_paths = []
    mask_paths = []
    
    # For every satellite image, verify and pair it with its mask
    for sat_path in sat_images:
        # Generate the matching mask path by replacing the suffix
        mask_path = sat_path.replace("_sat.jpg", "_mask.png")
        
        # Verify that the mask file actually exists on disk
        if os.path.exists(mask_path):
            image_paths.append(sat_path)
            mask_paths.append(mask_path)
            
    return image_paths, mask_paths


# ==========================================
# CUSTOM DATA GENERATOR
# ==========================================
class SatelliteDataGenerator(tf.keras.utils.Sequence):
    """
    A beginner-friendly data generator that loads and preprocesses batches
    of images and masks on the fly. This prevents running out of computer memory (RAM).
    """
    def __init__(self, image_paths, mask_paths, batch_size=8, target_size=(256, 256)):
        """
        Initializes the generator with dataset paths and parameters.
        """
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.batch_size = batch_size
        self.target_size = target_size

    def __len__(self):
        """
        Returns the number of batches per epoch.
        """
        # Calculate total batches, rounding up to include leftover samples
        return int(np.ceil(len(self.image_paths) / self.batch_size))

    def __getitem__(self, index):
        """
        Generates and returns one batch of preprocessed images and masks.
        """
        # Determine the slice of file paths for this batch
        start_idx = index * self.batch_size
        end_idx = (index + 1) * self.batch_size
        
        batch_images = self.image_paths[start_idx:end_idx]
        batch_masks = self.mask_paths[start_idx:end_idx]
        
        X = []
        Y = []
        
        # Load and preprocess each file pair in the batch
        for img_path, mask_path in zip(batch_images, batch_masks):
            # Use the coordinator function from preprocessing.py
            img, mask = preprocess_image_mask_pair(img_path, mask_path, self.target_size)
            X.append(img)
            Y.append(mask)
            
        # Convert lists to NumPy arrays (TensorFlow expects arrays)
        return np.array(X), np.array(Y)


# ==========================================
# TRAINING GRAPH PLOTTER
# ==========================================
def plot_training_history(history):
    """
    Plots the training and validation history for loss and accuracy side-by-side.
    This helps visually check if the model is training properly or overfitting.
    
    Parameters:
        history: The history object returned by model.fit().
    """
    epochs_range = range(1, len(history.history['loss']) + 1)
    
    plt.figure(figsize=(14, 5))
    
    # 1. Loss Graph (Training vs Validation Loss)
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, history.history['loss'], label='Training Loss')
    plt.plot(epochs_range, history.history['val_loss'], label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    # 2. Accuracy Graph (Training vs Validation Accuracy)
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, history.history['accuracy'], label='Training Accuracy')
    plt.plot(epochs_range, history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    
    # Display the plots
    plt.show()


# ==========================================
# MAIN TRAINING PIPELINE
# ==========================================
def train_model():
    """
    Coordinates the entire training pipeline: loads files, sets up model,
    configures callbacks, executes fit(), and prints success messages.
    """
    print("Step 1: Locating training and validation files...")
    train_images, train_masks = get_image_mask_pairs(TRAIN_DIR)
    val_images, val_masks = get_image_mask_pairs(VAL_DIR)
    
    print(f"-> Found {len(train_images)} training image-mask pairs.")
    print(f"-> Found {len(val_images)} validation image-mask pairs.")
    
    if len(train_images) == 0 or len(val_images) == 0:
        raise ValueError("Error: Could not find training or validation data. Verify data directories.")
        
    print("\nStep 2: Initializing data generators...")
    train_generator = SatelliteDataGenerator(train_images, train_masks, batch_size=BATCH_SIZE, target_size=IMAGE_SIZE)
    val_generator = SatelliteDataGenerator(val_images, val_masks, batch_size=BATCH_SIZE, target_size=IMAGE_SIZE)
    
    print("\nStep 3: Building U-Net model...")
    # Build U-Net architecture from model.py
    model = build_unet(input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3), num_classes=NUM_CLASSES)
    
    # Print model summary showing parameter count and layer shapes
    model.summary()
    
    print("\nStep 4: Compiling the model...")
    # Configure optimizer, sparse categorical loss, and pixel accuracy metric
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss=SparseCategoricalCrossentropy(),
        metrics=['accuracy']
    )
    
    # Ensure the directory to save the model exists
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    
    print("\nStep 5: Setting up Keras Callbacks...")
    # Callback 1: Saves the model parameters ONLY when validation loss improves
    checkpoint = ModelCheckpoint(
        filepath=MODEL_SAVE_PATH,
        monitor='val_loss',
        save_best_only=True,
        verbose=1
    )
    
    # Callback 2: Stops training early if validation loss does not decrease for 5 epochs
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    )
    
    # Callback 3: Dynamically drops the learning rate when validation loss stalls
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,       # New learning rate will be: current learning rate * factor
        patience=3,        # Wait 3 epochs before reducing learning rate
        min_lr=1e-6,      # Do not reduce learning rate past this minimum
        verbose=1
    )
    
    callbacks_list = [checkpoint, early_stopping, reduce_lr]
    
    print(f"\nStep 6: Starting training for {EPOCHS} epochs with batch size {BATCH_SIZE}...")
    # Start the training process using generators
    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=EPOCHS,
        callbacks=callbacks_list
    )
    
    print(f"\nTraining completed! The best model was saved to: {MODEL_SAVE_PATH}")
    
    print("\nStep 7: Plotting training curves...")
    plot_training_history(history)


if __name__ == "__main__":
    # Start the training process
    train_model()
