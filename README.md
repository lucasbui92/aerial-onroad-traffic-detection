# Urban Traffic CV Benchmarking: UAV & On-Road Multi-Task Analysis

## 📌 Project Aim
The primary aim of this project is to develop a computer vision demonstrator that identifies road users and predicts road usage by training machine learning models on a hybrid dataset of **on-road camera** and **UAV-based aerial** video data. 

This repository implements a modular pipeline to benchmark various deep learning architectures (CNNs and Transformers) across multi-task objectives including object identification, anomaly detection, and weather condition classification.

## 🎯 Objectives
1. **Multi-Perspective Data Analysis:** Analyze traffic data under varying lighting, weather, and urban terrains using both dashcam and aerial perspectives.
2. **Multi-Task Learning:** Train models to classify road users, detect road anomalies, and identify surface weather conditions.
3. **Architectural Benchmarking:** Compare **EfficientNet, ResNet, XceptionNet, MobileNet, and Vision Transformers (ViT)**.
4. **Efficiency Evaluation:** Evaluate computational performance (latency vs. accuracy) and compare models trained from scratch against those using transfer learning.
5. **Rigorous Evaluation:** Provide comparative analysis using training/validation metrics (Loss, Accuracy, Precision, Recall, F1-score).

## 📊 Dataset Setup
Since the dataset contains high-resolution imagery, it is not stored in this repository. 

1. **Download:** Access the traffic dataset via Google Drive here: [[Traffic Anomaly Dataset](https://drive.google.com/file/d/1c7fytkW28Yt607szkYjrqA97QbiXSuZO/view?usp=sharing)]
2. **Extract:** Download the ZIP file and extract it into the root directory of this project.
3. **Verify Structure:** Ensure your local folder structure matches the following exactly, or the data loader will fail:

```text
Urban-Traffic-CV-Benchmarking/
├── dataset/
│   ├── train/
│   │   ├── _annotations.coco.json
│   │   └── (images).jpg
│   ├── valid/
│   │   ├── _annotations.coco.json
│   │   └── (images).jpg
│   └── test/
│       ├── _annotations.coco.json
│       └── (images).jpg
```

## 📂 Project Structure
```text
├── dataset/               # Training, validation, and test folders (COCO format)
├── utils/                 # Core logic package
│   ├── __init__.py        # Package initialization
│   ├── data_loader.py     # COCO JSON parsing & Weather augmentation
│   ├── models.py          # Multi-task architecture factory
│   └── profiler.py        # Computational efficiency (latency/params) measurement
├── outputs/               # Saved model weights, JSON stats, and plots
├── train.py               # Main entry point for the benchmarking loop
├── evaluate.py            # Generates comparative visualizations and metrics
├── .gitignore             # Prevents dataset/weights from being pushed to Git
└── requirements.txt       # Project dependencies
```
