import os
import numpy as np
import matplotlib.pyplot as plt

# Import the analysis function from our existing analysis.py
from analysis import analyze_mask

# ==========================================
# CORE CHANGE DETECTION FUNCTIONS
# ==========================================

def validate_inputs(mask_before, mask_after):
    """
    Validates that both masks exist and have the same dimensions.
    
    Parameters:
        mask_before (np.ndarray): The first predicted mask.
        mask_after (np.ndarray): The second predicted mask.
        
    Returns:
        bool: True if valid, False otherwise.
    """
    if mask_before is None or mask_after is None:
        print("Error: One or both masks are None.")
        return False
        
    if mask_before.shape != mask_after.shape:
        print(f"Error: Dimension mismatch. Mask 1 shape {mask_before.shape} does not match Mask 2 shape {mask_after.shape}.")
        return False
        
    return True


def calculate_changes(stats_before, stats_after):
    """
    Calculates the change in percentage points for each land cover class.
    Formula: Change = After - Before
    
    Parameters:
        stats_before (dict): Stats dictionary from Mask 1.
        stats_after (dict): Stats dictionary from Mask 2.
        
    Returns:
        dict: A nested dictionary with before, after, and change values.
    """
    change_stats = {}
    
    # We iterate over the keys present in the stats dictionaries
    for class_name in stats_before.keys():
        before_val = stats_before[class_name]
        after_val = stats_after[class_name]
        
        # Calculate delta (difference) and round to 2 decimal places
        change_val = round(after_val - before_val, 2)
        
        change_stats[class_name] = {
            "before": before_val,
            "after": after_val,
            "change": change_val
        }
        
    return change_stats


def generate_change_map(mask_before, mask_after):
    """
    Compares the two masks pixel by pixel to create a binary change map.
    Where classes differ, the pixel is set to 1. Where they are the same, it is 0.
    
    Parameters:
        mask_before (np.ndarray): The first predicted mask.
        mask_after (np.ndarray): The second predicted mask.
        
    Returns:
        np.ndarray: A binary 2D array of the same shape.
    """
    # Create an array of zeros with the same shape and type
    change_map = np.zeros_like(mask_before, dtype=np.uint8)
    
    # Find where the pixel values are different
    different_pixels = mask_before != mask_after
    
    # Set those positions to 1
    change_map[different_pixels] = 1
    
    return change_map


# ==========================================
# COORDINATOR FUNCTION
# ==========================================

def detect_change(mask_before, mask_after, year_before, year_after):
    """
    Main coordinator function to execute the change detection workflow.
    
    Parameters:
        mask_before (np.ndarray): Mask of the early year.
        mask_after (np.ndarray): Mask of the later year.
        year_before (int/str): The early year (e.g. 2020).
        year_after (int/str): The later year (e.g. 2025).
        
    Returns:
        tuple: (change_statistics_dict, binary_change_map)
    """
    # 1. Validate the masks
    if not validate_inputs(mask_before, mask_after):
        return None, None
        
    # 2. Get percentages using analysis.py
    stats_before = analyze_mask(mask_before)
    stats_after = analyze_mask(mask_after)
    
    if stats_before is None or stats_after is None:
        print("Error: Could not generate statistics from one or both masks.")
        return None, None
        
    # 3. Calculate percentage deltas
    change_results = calculate_changes(stats_before, stats_after)
    
    # 4. Generate binary change map
    change_map = generate_change_map(mask_before, mask_after)
    
    return change_results, change_map


# ==========================================
# OUTPUT & VISUALIZATION FUNCTIONS
# ==========================================

def print_change_summary(change_results, year_before, year_after):
    """
    Prints the change detection statistics to the console in a clear layout.
    """
    if change_results is None:
        return
        
    print("\n==========================================")
    print("        Change Detection Results")
    print(f"       Comparing: {year_before} -> {year_after}")
    print("==========================================")
    
    for class_name, metrics in change_results.items():
        before_pct = metrics["before"]
        after_pct = metrics["after"]
        diff = metrics["change"]
        
        # Format the sign of the difference for clarity (+ / -)
        sign = "+" if diff > 0 else ""
        
        print(f"{class_name:<12}")
        print(f"  {year_before:<4} : {before_pct:>6.2f} %")
        print(f"  {year_after:<4} : {after_pct:>6.2f} %")
        print(f"  Change : {sign}{diff:>5.2f} %")
        print("------------------------------------------")
    print()


def display_change_map(change_map, title="Land Cover Change Map", output_path=None):
    """
    Visualizes the binary change map using Matplotlib.
    Changed pixels are shown in light color, unchanged in dark color.
    """
    if change_map is None:
        return
        
    plt.figure(figsize=(6, 6))
    
    # Display the binary change map
    # cmap="gray" shows 0 as black and 1 as white
    plt.imshow(change_map, cmap="gray")
    plt.title(title, fontsize=12, fontweight="bold")
    plt.axis("off")
    
    plt.tight_layout()
    
    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        plt.savefig(output_path, dpi=150)
        print(f"-> Change map image saved successfully to: {output_path}")
        
    plt.show()
    plt.close()


# ==========================================
# SELF-TEST DEMO EXECUTION
# ==========================================
if __name__ == "__main__":
    print("Running self-test for change_detection.py...")
    
    # Create two dummy masks (10x10) representing 2020 and 2025
    # 2020: 30 pixels Urban (0), 70 pixels Vegetation (1)
    dummy_mask_2020 = np.array([0]*30 + [1]*70).reshape((10, 10))
    
    # 2025: 45 pixels Urban (0), 55 pixels Vegetation (1) [Urbanization occurred]
    dummy_mask_2025 = np.array([0]*45 + [1]*55).reshape((10, 10))
    
    # Run change detection
    results, change_map = detect_change(dummy_mask_2020, dummy_mask_2025, 2020, 2025)
    
    # Print console output
    print_change_summary(results, 2020, 2025)
    
    # Visualize and save the change map
    display_change_map(change_map, title="Self-Test Change Map (2020 -> 2025)", output_path=os.path.join("outputs", "self_test_change_map.png"))
