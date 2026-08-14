import os
import google.generativeai as genai
from dotenv import load_dotenv

# ==========================================
# CONFIGURATION & INITIALIZATION
# ==========================================

def load_api_key():
    """
    Loads environment variables from the .env file and retrieves the Gemini API key.
    
    Returns:
        str: The API key, or None if not found/unset.
    """
    # Load environment variables from .env file
    load_dotenv()
    
    # Retrieve the API key
    api_key = os.getenv("GEMINI_API_KEY")
    
    # Check if the key is empty or still the default placeholder
    if not api_key or api_key == "YOUR_GEMINI_API_KEY_HERE":
        return None
        
    return api_key


def configure_gemini():
    """
    Retrieves the API key and configures the Google Generative AI library.
    
    Returns:
        google.generativeai.GenerativeModel: The configured Gemini model object, or None if config fails.
    """
    api_key = load_api_key()
    
    if api_key is None:
        print("Error: GEMINI_API_KEY is not set or is still the default placeholder in your .env file.")
        return None
        
    try:
        # Configure the Google Generative AI library with the loaded API key
        genai.configure(api_key=api_key)
        
        # Initialize and return the recommended model (gemini-2.5-flash for text generation)
        model = genai.GenerativeModel("gemini-2.5-flash")
        return model
    except Exception as e:
        print(f"Error configuring Gemini API: {e}")
        return None


# ==========================================
# REPORT GENERATION FUNCTIONS
# ==========================================

def generate_image_analysis_report(stats):
    """
    Generates a natural-language report summarizing the land-cover stats for a single image.
    
    Parameters:
        stats (dict): Simplified land-cover percentage stats from analysis.py.
                      Example: {"Urban": 21.30, "Vegetation": 58.40, ...}
                      
    Returns:
        str: The generated report text.
    """
    # 1. Initialize the Gemini model
    model = configure_gemini()
    
    if model is None:
        return "Unable to generate report. Please configure your GEMINI_API_KEY in the .env file."
        
    # 2. Engineer the prompt by formatting our processed statistics
    prompt = f"""
You are an expert environmental analyst.

Analyze the following land-cover classification statistics and generate a professional report.

Land Cover Statistics:
{stats}

Follow these instructions carefully:

1. Start with the heading:
   LAND COVER ANALYSIS REPORT

2. First provide a legend in bullet points:
   • Urban -
   • Vegetation -
   • Water -
   • Barren -
   • Unknown -

3. Then create the following sections:
start these sections from new line 
-1. Overview
Write 2-3 sentences summarizing the overall land-cover distribution.

-2. Land Cover Statistics
Present the percentages as bullet points.

Example:
• Urban: 41.62%
• Vegetation: 27.20%
• Water: 19.02%
• Barren: 12.17%
• Unknown: 0%

-3. Key Observations
Write 4-6 bullet points highlighting the most important findings, such as:
- Which class is dominant.
- Whether the area is highly urbanized.
- Presence of vegetation.
- Presence of water bodies.
- Presence of barren land.

-4. Environmental Interpretation
Write one medium-length paragraph explaining what these statistics indicate about the study area from an environmental perspective.

-5. Conclusion
Write a short conclusion (2-3 sentences).

Important Rules:
- Keep the report between 300 and 450 words.
- Use simple, professional English.
- Avoid repeating the same information.
- Do not exaggerate or speculate beyond the provided statistics.
- Do not use markdown code blocks.
- Do not greet the user.
- Do not write phrases like "Based on the provided data".
- Make the report suitable for displaying directly inside a web application.
"""
    
    # 3. Call the Gemini API and return the response
    try:
        response = model.generate_content(prompt)
        # Ensure we got a valid response text back
        if response and response.text:
            return response.text.strip()
        else:
            return "Unable to generate report. Please try again later."
    except Exception as e:
        print(f"Gemini API Error: {e}")
        return "Unable to generate report. Please try again later."


def generate_change_detection_report(changes, year_before, year_after):
    """
    Generates a natural-language report summarizing the differences between two images over time.
    
    Parameters:
        changes (dict): Nested changes dictionary from change_detection.py.
        year_before (int/str): The early year (e.g. 2020).
        year_after (int/str): The later year (e.g. 2025).
                      
    Returns:
        str: The generated report text.
    """
    # 1. Initialize the Gemini model
    model = configure_gemini()
    
    if model is None:
        return "Unable to generate report. Please configure your GEMINI_API_KEY in the .env file."
        
    # 2. Engineer the prompt for comparing the statistics over time
    prompt = f"""
    You are an urban planner and environmental analyst. Write a in detail, professional change detection report comparing land-cover from {year_before} to {year_after} based on the following data:
    
    {changes}
    
    Instructions:
    -also tell which color shows which class in bullet points in starting 
    - Describe the land-cover trends from {year_before} to {year_after} (e.g. did Urban increase, did Vegetation decrease).
    - Summarize the environmental or structural implications of these changes in simple, clear language.
    - write the response in points and paraghaph both
    - Do not write any markdown code blocks or introduction greeting. Get straight to the analysis.
    """
    
    # 3. Call the Gemini API and return the response
    try:
        response = model.generate_content(prompt)
        if response and response.text:
            return response.text.strip()
        else:
            return "Unable to generate report. Please try again later."
    except Exception as e:
        print(f"Gemini API Error: {e}")
        return "Unable to generate report. Please try again later."


# ==========================================
# SELF-TEST DEMO EXECUTION
# ==========================================
if __name__ == "__main__":
    print("Testing report_generator.py (Demo Mode)...")
    
    # Mock data to simulate analysis.py and change_detection.py outputs
    mock_stats = {
        "Urban": 21.30,
        "Vegetation": 58.40,
        "Water": 14.20,
        "Barren": 5.10,
        "Unknown": 1.00
    }
    
    mock_changes = {
        "Urban": {"before": 18.0, "after": 24.0, "change": 6.0},
        "Vegetation": {"before": 60.0, "after": 54.0, "change": -6.0},
        "Water": {"before": 12.0, "after": 13.0, "change": 1.0},
        "Barren": {"before": 8.0, "after": 8.0, "change": 0.0},
        "Unknown": {"before": 2.0, "after": 1.0, "change": -1.0}
    }
    
    # Test loading - if API key is not configured, it will print warning and return demo messages
    api_key_status = load_api_key()
    if api_key_status is None:
        print("\n[NOTE] Running in Offline Demo mode because GEMINI_API_KEY is not set.")
        
        # Offline Demo outputs mapping what the LLM would output
        demo_analysis = (
            "The analyzed satellite image is dominated by vegetation, covering approximately 58.4% of the area. "
            "Urban land occupies about 21.3%, indicating moderate development. Water bodies account for around 14.2%, "
            "while barren land is limited to 5.1%."
        )
        demo_changes = (
            "Between 2020 and 2025, urban land increased by approximately 6%, while vegetation decreased by 6%. "
            "This suggests urban expansion into previously vegetated regions. Water bodies remained relatively stable, "
            "experiencing a minimal 1% increase."
        )
        
        print("\n--- Image Analysis Report (Offline Demo) ---")
        print(demo_analysis)
        print("\n--- Change Detection Report (Offline Demo) ---")
        print(demo_changes)
    else:
        print("\n[NOTE] API key detected. Querying Gemini API...")
        
        print("\n--- Generating Image Analysis Report ---")
        print(generate_image_analysis_report(mock_stats))
        
        print("\n--- Generating Change Detection Report ---")
        print(generate_change_detection_report(mock_changes, 2020, 2025))
