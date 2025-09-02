# One Pixel Can Change the Diagnosis  
**Adversarial and Non-Adversarial Robustness and Uncertainty in Breast Ultrasound Classification**

This repository contains the code, models, and experiments for the paper:  

**One Pixel Can Change the Diagnosis: Adversarial and Non-Adversarial Robustness and Uncertainty in Breast Ultrasound Classification Models**  
Accepted at the **2025 Fall Symposium Series: Safe, Ethical, Certified, Uncertainty-aware, Robust, and Explainable AI for Health (SECURE-AI4H 2025)**.  
The proceedings will be made available online later.  

---

## 📂 Repository Structure
```
.
├── busi_classification.py        # Training/evaluation script for ResNet-50 on BUSI dataset
├── uncertainty.py                # Baseline uncertainty estimation
├── uncertainty_analysis.py       # Evaluation & statistical analysis of uncertainty results
├── uncertainty_onepixel.py       # One-pixel adversarial attack
├── uncertainty_onepixel_black.py # One-pixel black attack variant
├── OnePixel.py                   # Core implementation of one-pixel attack
├── OnePixelBlack.py              # Black variant of one-pixel attack
├── train.csv                     # Training split (paths + labels)
├── test.csv                      # Test split (paths + labels)
├── resnet50_busi.pth             # Pretrained ResNet-50 model weights
├── requirements.txt              # Project dependencies
└── README.md                     # (this file)
```

---

## 🚀 Getting Started

### 1. Requirements
Install dependencies using:
```bash
pip install -r requirements.txt
```

**requirements.txt**
```
torch>=2.1
torchvision>=0.16
numpy>=1.21
pandas>=1.3
scipy>=1.8
scikit-learn>=1.1
pillow>=9.0
tqdm>=4.64
torchattacks>=3.5
```

👉 **CUDA note:**  
If you have NVIDIA GPUs, install PyTorch with the matching CUDA wheels from [pytorch.org](https://pytorch.org/get-started/locally/).  
Example (CUDA 11.8):  
```bash
pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 --index-url https://download.pytorch.org/whl/cu118
```

---

### 2. Dataset

This project uses the **Breast Ultrasound Images (BUSI) dataset**, originally presented in the paper:

- W. Al-Dhabyani et al., *"Dataset of Breast Ultrasound Images"*, *Data in Brief*, vol. 28, 2020, 104863.  
  The dataset includes 780 PNG ultrasound images (average size: 500×500 pixels) of breasts from women aged between 25 and 75, annotated into three categories: **normal**, **benign**, and **malignant**. Ground truth mask images are also provided.:contentReference[oaicite:1]{index=1}

A convenient version of the dataset is available on Kaggle for easy access.:contentReference[oaicite:2]{index=2}


---

### 3. Training
To train a baseline ResNet-50 classification model:
```bash
python busi_classification.py --train_csv train.csv --test_csv test.csv --epochs 50
```

---

### 4. Adversarial One-Pixel Attack
Run one-pixel adversarial attack:
```bash
python uncertainty_onepixel.py --model resnet50_busi.pth --test_csv test.csv
```

Run one-pixel **black variant**:
```bash
python uncertainty_onepixel_black.py --model resnet50_busi.pth --test_csv test.csv
```

---

### 5. Uncertainty Analysis
Evaluate robustness and uncertainty under adversarial and non-adversarial conditions:
```bash
python uncertainty_analysis.py --results_dir ./results/
```

---

## 📊 Results (from the paper)
- **Adversarial Vulnerability**: A single pixel change can drastically alter diagnosis.  
- **Uncertainty Estimation**: Helps flag unreliable predictions under adversarial perturbations.  
- **Robustness Gap**: Baseline ResNet-50 demonstrates susceptibility to both adversarial and natural perturbations.  

(Detailed results and figures will be included once the paper is online.)

---

## 📑 Citation
If you use this code, please cite our work:

The BibTeX entry will be provided once the paper is published online.  

---

## 📬 Contact
For questions or collaborations, please contact:  
**Dr. Kuan Huang**  
Assistant Professor, Department of Computer Science and Technology  
Kean University  
