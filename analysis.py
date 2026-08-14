import numpy as np

# Mapping of original U-Net class indices to their names
# 0 = Urban, 1 = Agriculture, 2 = Rangeland, 3 = Forest, 4 = Water, 5 = Barren, 6 = Unknown
CLASS_NAMES = {
    0: "Urban",
    1: "Agriculture",
    2: "Rangeland",
    3: "Forest",
    4: "Water",
    5: "Barren",
    6: "Unknown"
}

def analyze_mask(class_mask):
    """
    Main function to analyze the predicted land cover mask and calculate percentages.
    
    Parameters:
        class_mask (np.ndarray): 2D array of class indices.
        
    Returns:
        dict: A dictionary containing percentages of each land cover category.
    """
    # Step 1: Basic validation check
    if class_mask is None or class_mask.size == 0:
        print("Error: Invalid or empty mask.")
        return None
        
    total_pixels = class_mask.size
    
    # Step 2 & 3: Count pixels and calculate percentages for all 7 original classes
    percentages = {}
    for class_idx in range(7):
        # Count how many pixels match this class index
        pixel_count = np.sum(class_mask == class_idx)
        # Calculate percentage: (class pixels / total pixels) * 100
        percentage = (pixel_count / total_pixels) * 100
        # Round to 2 decimal places
        percentages[class_idx] = round(percentage, 2)
        
    # Step 4: Merge vegetation classes (Agriculture = 1, Rangeland = 2, Forest = 3)
    vegetation_pct = percentages[1] + percentages[2] + percentages[3]
    vegetation_pct = round(vegetation_pct, 2)
    
    # Step 5: Create the final statistics dictionary
    final_stats = {
        "Urban": percentages[0],
        "Vegetation": vegetation_pct,
        "Water": percentages[4],
        "Barren": percentages[5],
        "Unknown": percentages[6]
    }
    
    return final_stats


def print_statistics(stats):
    """
    Prints the land cover statistics to the console in a clean format.
    
    Parameters:
        stats (dict): The statistics dictionary to print.
    """
    if stats is None:
        return
        
    print("\nLand Cover Statistics\n")
    for class_name, percentage in stats.items():
        print(f"{class_name} : {percentage} %")
    print()


if __name__ == "__main__":
    print("Running self-test for simplified analysis.py...")
    
    # Create a small dummy mask (100 pixels total)
    # Urban (0) = 15, Agriculture (1) = 25, Forest (3) = 35, Barren (5) = 25
    dummy_mask = np.array([0]*15 + [1]*25 + [3]*35 + [5]*25)
    
    # Run analysis and print stats
    results = analyze_mask(dummy_mask)
    print_statistics(results)
