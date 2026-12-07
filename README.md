# Short-Term Atlantic Tropical Cyclone Trajectory and Intensity Forecasting

**Course:** DS 312 – Machine Learning Final Project  
**Author:** Leo Sivagar (Embry-Riddle Aeronautical University)

## Overview
This repository contains the PyTorch implementation for short-term (6h–24h) North Atlantic tropical cyclone trajectory and intensity forecasting. The project compares a **Bidirectional Long Short-Term Memory (Bi-LSTM)** encoder against a standard **unidirectional LSTM** baseline using historical satellite-era records from NOAA's Revised Atlantic Hurricane Database (HURDAT2, 1980–2023).

To prevent data leakage, bidirectional encoding is applied strictly over the past **48-hour lookback window** (8 consecutive 6-hour observations), and storms are split chronologically by year:
* **Training:** 1980–2014 (8,855 windows)
* **Validation:** 2015–2018 (1,433 windows)
* **Testing:** 2019–2023 (1,977 windows)

## Repository Structure
```text
Cyclone_Prediction/
├── hurdat2_forecasting.py   # Main data pipeline, PyTorch models, training, and plotting
├── requirements.txt         # Python package dependencies
├── .gitignore               # Excludes raw datasets, caches, and model checkpoints
└── README.md                # Setup and execution instructions
```

## Dataset
Per course guidelines, the raw dataset is not committed to this repository. When you run the script, it will automatically download the official NOAA HURDAT2 file (`hurdat2-1851-2023-051124.txt`) from the National Hurricane Center into your working directory.

## Installation & Setup
1. **Clone the repository:**
   ```bash
   git clone https://github.com/LeoSivagar/Cyclone_Prediction.git
   cd Cyclone_Prediction
   ```

2. **(Optional) Create and activate a virtual environment:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Running the Code
Execute the main script from the project directory:
```bash
python hurdat2_forecasting.py
```

The script will:
1. Download and parse the NOAA HURDAT2 dataset (filtered to 1980–2023, 650 unique storms, 19,131 observations).
2. Train both the unidirectional LSTM baseline and the Bi-LSTM model using `AdamW` and Huber (`SmoothL1Loss`) loss.
3. Print test-set Track MAE (km), Wind RMSE (kt), and Central Pressure RMSE (hPa) across 6h, 12h, 18h, and 24h lead times.
4. Save publication-ready IEEE figures to `figures/` and LaTeX tables to `tables/`.

## Key Results (2019–2023 Test Set)
| Lead Time | Track MAE (km) LSTM / **Bi-LSTM** | Wind RMSE (kt) LSTM / **Bi-LSTM** | Pressure RMSE (hPa) LSTM / **Bi-LSTM** |
| :---: | :---: | :---: | :---: |
| **6h** | 167.8 / **153.7** | 6.79 / **5.73** | 4.31 / **4.20** |
| **12h** | 168.4 / **150.8** | 8.62 / **8.25** | 5.84 / **5.76** |
| **18h** | 220.2 / **203.6** | 10.87 / **10.71** | 7.71 / **7.56** |
| **24h** | 295.3 / **279.0** | 12.84 / **12.68** | 9.34 / **9.10** |