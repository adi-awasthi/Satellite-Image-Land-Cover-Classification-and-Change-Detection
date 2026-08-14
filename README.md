# Satellite Image Land Cover Analysis

A Flask web app that uses a U-Net deep learning model to segment satellite imagery into land-cover classes (urban, agriculture, rangeland, forest, water, barren, unknown) and generates AI-written analysis reports via the Gemini API. It supports both single-image analysis and before/after change detection between two images.

## Features

- **Image analysis** — upload a satellite image, get a pixel-wise land-cover segmentation mask, an overlay visualization, class-percentage statistics, and an AI-generated report.
- **Change detection** — upload two images from different time periods and get a binary change map, before/after statistics per class, and an AI-generated comparison report.
- U-Net semantic segmentation model trained on the [DeepGlobe Land Cover Classification dataset](http://deepglobe.org/).

## Project structure

```
app.py                  Flask web server and routes
model.py                U-Net architecture (Keras)
train.py                Training pipeline
predict.py              Inference pipeline (load model, preprocess, predict, save results)
preprocessing.py        Image/mask loading, resizing, normalization, RGB <-> class-index mapping
preprocess_dataset.py   Offline dataset resizing script
analysis.py             Land-cover class percentage statistics
change_detection.py     Before/after change map and delta statistics
report_generator.py     Gemini API report generation
templates/              HTML templates
static/                 CSS/JS assets
```

## Setup

1. **Clone and install dependencies**

   ```bash
   git clone <your-repo-url>
   cd sat_analysis
   pip install -r requirements.txt
   ```

2. **Configure the Gemini API key**

   Create a `.env` file in the project root:

   ```
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

3. **Get a trained model**

   The trained model file is not included in this repository (large binary). Either:
   - Train your own with `python train.py` (requires the DeepGlobe dataset, see below), or
   - Place a compatible `.keras` model file at `trained_model/unet_model.keras`.

4. **Dataset (only needed for training)**

   Download the [DeepGlobe Land Cover Classification dataset](https://www.kaggle.com/datasets/balraj98/deepglobe-land-cover-classification-dataset) and arrange it as:

   ```
   deep_globe_dataset/
     train/
     validation_set(mask)/
     test/
   ```

   Optionally run `preprocess_dataset.py` to resize images offline before training.

## Running the app

```bash
python app.py
```

Then open `http://127.0.0.1:5000` in your browser.

## Land cover classes

| Class | Color |
|---|---|
| Urban | Cyan |
| Agriculture | Yellow |
| Rangeland | Magenta |
| Forest | Green |
| Water | Blue |
| Barren | White |
| Unknown | Black |

## Notes

- `uploads/` and `outputs/` are created automatically at runtime and are git-ignored.
- Dataset directories (`deep_globe_dataset/`, `data_resized/`) and the trained model (`trained_model/`) are git-ignored due to size — see setup steps above.
