# 🦅 SkyScope — Bird vs Drone AI Classifier

A deep learning project that detects and classifies aerial objects as **Birds** or **Drones** using a custom CNN, transfer learning models, and YOLOv8 — with a sleek Streamlit web app interface.

---

## 📁 Project Structure

```
SkyScope/
│
├── Aerial_Object_Detection.ipynb   # Training notebook (CNN + Transfer Learning)
├── YoloModel.ipynb                 # YOLOv8 object detection notebook
├── streamlit_app.py                # Streamlit web app (SkyScope UI)
├── requirements.txt                # Python dependencies
└── README.md                       # You are here
```

### Dataset Structure (not included — download separately)
```
classification_dataset/
├── train/
│   ├── bird/
│   └── drone/
├── valid/
│   ├── bird/
│   └── drone/
└── test/
    ├── bird/
    └── drone/
```

---

## 🧠 Models Used

| Model | Type | Notes |
|---|---|---|
| Custom CNN | Built from scratch | 4 conv blocks + dense classifier |
| ResNet50 | Transfer Learning | Fine-tuned last 30 layers |
| MobileNetV2 | Transfer Learning | Fine-tuned last 20 layers |
| EfficientNetB0 | Transfer Learning | Fine-tuned last 20 layers |
| YOLOv8 | Object Detection | Bounding box detection |

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/SanaXD25/Aerial_Object_Detection.git
cd skyscope-bird-vs-drone
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
venv\Scripts\activate        
# source venv/bin/activate   
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 How to Run

### Step 1 — Train the Classification Models
1. Open `Aerial_Object_Detection.ipynb` in Jupyter or VS Code
2. In **Cell 4**, update `BASE_DIR` to your dataset path:
   ```python
   BASE_DIR = r'C:\Users\sanas\Downloads\classification_dataset'
   ```
3. Run all cells top to bottom
4. Trained models will be saved as `.keras` files

### Step 2 — Train the YOLO Model
1. Open `YoloModel.ipynb`
2. Run all cells — this trains and saves the YOLOv8 model

### Step 3 — Launch the Streamlit App
```bash
streamlit run streamlit_app.py
```
Then open your browser at `http://localhost:8501`

---

## 📊 Dataset

- **Source:** Roboflow
- **Total Images:** 3,319
- **Classes:** Bird, Drone
- **Splits:** Train / Validation / Test

---

## 🛠 Requirements

- Python 3.9+
- TensorFlow 2.13+
- PyTorch 2.0+
- Ultralytics YOLOv8
- Streamlit 1.28+
- OpenCV, NumPy, Pandas, Matplotlib, Seaborn, scikit-learn

Install all with:
```bash
pip install -r requirements.txt
```

---

## ✨ Features

- Upload any aerial image and get instant Bird/Drone classification
- Confidence score with visual progress bar
- YOLOv8 bounding box detection with downloadable output
- Animated sky-themed UI with dark mode
- Supports 4 different CNN model comparisons

---

## 👤 Author

Made by **Sana Kauser V**
