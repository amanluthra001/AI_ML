# Spot the Fake Photo (Real Object vs. Screen Photo Detection)

![Live Demo](https://img.shields.io/badge/Live_Demo-Available-success?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.8+-blue?style=for-the-badge)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C?style=for-the-badge)

**Try the live web application here: [https://spot-the-fake-photo-ni1y.onrender.com/](https://spot-the-fake-photo-ni1y.onrender.com/)**

## 📖 Project Overview
This project solves a challenging Computer Vision problem: detecting whether a photo was taken of a real-world physical object, or if it was captured from a digital screen (also known as a "recapture" or "spoofing" attack). This is a critical security feature for biometric authentication and anti-fraud systems.

When a camera takes a photo of a digital screen, microscopic structural artifacts (such as Moiré patterns and pixel grids) are captured. Our Machine Learning pipeline detects these imperceptible high-frequency artifacts using Transfer Learning.

## 🚀 Features
- **Highly Accurate Detection:** Achieves **>96% Validation Accuracy** using a fine-tuned MobileNetV3-Small architecture.
- **Transfer Learning Setup:** Freezes base ImageNet weights and trains a custom classification head to prevent catastrophic forgetting on small datasets.
- **Robust Data Augmentation:** Utilizes random resized cropping, horizontal flipping, and color jitter to ensure real-world generalization.
- **Premium Web Demo:** Features a stunning "neon glassmorphism" UI built with vanilla HTML/CSS/JS and powered by a lightweight Flask server.
- **Production Ready:** Automatically deployed on Render via GitHub integration.

## 🛠️ Technology Stack
* **Deep Learning Framework:** PyTorch, TorchVision
* **Base Model Architecture:** MobileNetV3 (Small)
* **Backend API:** Flask, Gunicorn
* **Frontend:** HTML5, Premium Vanilla CSS, JavaScript
* **Deployment:** Render.com

## 💻 How to Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/amanluthra001/AI_ML.git
cd AI_ML
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Web Server
```bash
python app.py
```
Open your browser and navigate to `http://127.0.0.1:5000`.

### 4. (Optional) Retrain the Model
If you want to train the model on your own dataset:
1. Create a `dataset/` folder in the root directory.
2. Inside `dataset/`, create two subfolders: `real/` (for physical photos) and `screen/` (for screen captures).
3. Run the training script:
```bash
python train.py
```
The script uses a `StepLR` learning rate scheduler and L2 regularization to prevent overfitting, automatically saving the best weights to `model.pth`.

## 🧠 Model Architecture & Training Strategy
To hit our target accuracy of >95% on a highly constrained dataset, we applied the following techniques:
1. **Model Selection:** MobileNetV3 was chosen for its extreme parameter efficiency, making it perfect for rapid CPU inference.
2. **Transfer Learning Lockdown:** Rather than training from scratch (which destroys pre-learned Gabor filters and edge detectors), the base network was entirely frozen (`requires_grad = False`). Only the final fully-connected layers were optimized.
3. **Hyperparameter Tuning:** 
   * Optimizer: Adam (Learning Rate = 0.005)
   * Weight Decay: 1e-4 (L2 Regularization)
   * Scheduler: StepLR (decays by 0.5 every 5 epochs)

## 📝 License
This project was built for an AI/ML Computer Vision assignment and is open-source.
