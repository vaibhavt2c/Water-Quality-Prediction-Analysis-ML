[README.md](https://github.com/user-attachments/files/36060260/README.md)
#  Water Quality Prediction and Analysis ML

An end-to-end machine learning project and interactive **Streamlit** web application that predicts whether a water sample is potable (safe for drinking) based on 9 physical and chemical water quality measurements.

##  Live Demo
> **App Link:** `[Launch Water Quality Prediction App](https://water-quality-prediction-analysis-ml-nq5eczahke2grxrzvidlh8.streamlit.app/)`

---

## Project Overview
Access to safe drinking water is critical for public health. This project explores water quality data, handles missing values and class imbalance, evaluates classification models, and deploys the best-performing **Random Forest** pipeline as a real-time screening web app.

### Features Used (9 Inputs)
| Feature | Unit | Description |
| :--- | :--- | :--- |
| **pH** | 0 – 14 | Acid–base balance of the water |
| **Hardness** | mg/L | Capacity of water to precipitate soap (calcium & magnesium salts) |
| **Solids (TDS)** | ppm | Total dissolved organic and inorganic minerals |
| **Chloramines** | ppm | Disinfectant concentration used in public water systems |
| **Sulfate** | mg/L | Naturally occurring dissolved mineral content |
| **Conductivity** | μS/cm | Electrical conductivity based on dissolved ions |
| **Organic Carbon** | ppm | Total organic carbon from natural and synthetic sources |
| **Trihalomethanes** | μg/L | Chemical byproducts of chlorine-based water treatment |
| **Turbidity** | NTU | Cloudiness of water caused by suspended solids |

**Target Variable:** `Potability` (`1` = Potable, `0` = Not Potable)

---

##  Model Pipeline
- **Preprocessing:** `SimpleImputer(strategy="median")` to handle missing measurements cleanly without data leakage.
- **Algorithm:** `RandomForestClassifier` (`n_estimators=200`, `class_weight="balanced"`).
- **Training & Serialization:** Built in `water_quality_prediction.py` and saved as `best_water_potability_model.joblib` for fast inference in Streamlit.

---

## 📁 Repository Structure
```text
Water-Quality-Prediction-Analysis-ML/
├── app.py                              # Streamlit web application
├── water_quality_prediction.py         # Data analysis, model training, and evaluation script
├── best_water_potability_model.joblib  # Trained Random Forest pipeline
├── requirements.txt                    # Python dependencies
└── README.md                           # Project documentation
```

---

## ▶Run Instructions

### Prerequisites
- Python 3.9+ installed on your machine
- `pip` package manager

### 1. Clone the Repository
```bash
git clone https://github.com/vaibhavt2c/Water-Quality-Prediction-Analysis-ML.git
cd Water-Quality-Prediction-Analysis-ML
```

### 2. (Optional) Create and Activate a Virtual Environment
- **Windows (PowerShell):**
  ```powershell
  python -m venv venv
  .\venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. (Optional) Run the Training & Analysis Script
If you want to retrain the model and regenerate `best_water_potability_model.joblib` (requires `water_potability.csv` in the same folder):
```bash
python water_quality_prediction.py
```

### 5. Launch the Streamlit Web App
```bash
streamlit run app.py
```
*(If `streamlit` is not recognized, run `python -m streamlit run app.py` instead.)*

### 6. Use the App
1. Open the local URL shown in your terminal (usually `http://localhost:8501`).
2. Enter the 9 water quality measurements into the input fields.
3. Click **Predict Potability** to view the classification (`Potable` or `Not Potable`) and confidence probabilities.
4. Press `Ctrl + C` in the terminal to stop the server when finished.

---

## Limitations & Disclaimer
- **Educational Screening Only:** This application is built for machine learning demonstration and preliminary screening it **cannot** replace certified laboratory water testing.
- **Data Limitations:** The dataset only includes physical and chemical parameters and does **not** measure biological contaminants (such as *E. coli* or bacteria) or heavy metals (such as lead or arsenic).
- **Class Overlap:** Potable and non-potable water samples show significant feature overlap in the dataset, which limits real-world predictive accuracy on unseen samples.
