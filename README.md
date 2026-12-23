# 🛡️ SURAKSHA – AI Road Safety Monitoring System

**An AI-powered road safety monitoring prototype designed to improve the safety of two-wheelers and pedestrians.**

## 📌 About the Project

SURAKSHA is an AI-based road safety monitoring system that uses computer vision and object detection to identify potential road-safety concerns from images and videos.

The system analyses road scenes, generates visual warnings and displays detected events through a Streamlit-based Controller Dashboard.

## 🎯 Objectives

- Encourage helmet usage among two-wheeler riders.
- Monitor vehicles and road activity.
- Identify pedestrians and potential vehicle-proximity concerns.
- Analyse basic road visibility conditions.
- Provide a dashboard for reviewing detected warnings.

## 🚦 Project Modules

### 1. Road Rule Violations
- Helmet detection using a custom-trained YOLO model.
- Identification of riders with and without helmets.
- Visual warnings for detected helmet violations.

### 2. Traffic & Vehicle Monitoring
- Detection of cars, motorcycles, buses and trucks.
- Vehicle counting.
- Basic vehicle-presence monitoring.

### 3. Pedestrian Safety
- Pedestrian detection.
- Basic rider and pedestrian classification.
- Experimental vehicle-proximity warnings.

### 4. Road & Environmental Conditions
- Image brightness analysis.
- Contrast-based visibility assessment.
- Basic low-light and poor-visibility warnings.

## 🖥️ Controller Dashboard

SURAKSHA includes a Streamlit dashboard that displays generated alerts and allows users to:

- View detected warnings.
- Monitor pending alerts.
- Acknowledge alerts.
- Mark alerts as resolved.
- Export alert records as CSV.

**Note:** The current dashboard is a local prototype. It does not transmit alerts to an actual traffic control room or emergency service.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| YOLOv8 | Object detection |
| OpenCV | Image and video processing |
| Streamlit | Interactive dashboard |
| NumPy | Numerical operations |
| Pandas | Alert data management |

## 📂 Project Structure

```text
SURAKSHA/
│
├── app.py
├── helmet_detection.py
├── test_yolo.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── screenshots/
```

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone <YOUR-REPOSITORY-URL>
cd SURAKSHA
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Add model weights

Place the required model files in the project root:

- `yolov8n.pt` – YOLOv8 Nano model.
- `best.pt` – Custom helmet detection model.

These model files are not included in this repository.

### 6. Run the application

```bash
streamlit run app.py
```

## 🔮 Future Improvements

- Triple-riding detection.
- Traffic signal violation detection.
- Improved pedestrian proximity estimation.
- Pothole and weather-condition detection.
- Real-time camera integration.
- Remote alert and notification integration.
- Improved model accuracy and validation.

## ⚠️ Limitations

SURAKSHA is an experimental academic prototype. Its detection results and image-based safety warnings require human verification. Image-space proximity estimates do not represent calibrated physical distances or reliable collision predictions.

## 👨‍💻 Project Status

**Development Stage:** Prototype

This project demonstrates the application of computer vision and AI techniques to road safety monitoring.

---

*SURAKSHA – Towards Safer Roads Through AI.*
