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

### 1) Requirements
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

> **CUDA note:** If you have NVIDIA GPUs, install PyTorch with the matching CUDA wheels from https://pytorch.org/get-started/locally/.  
> Example (CUDA 11.8):  
> ```bash
> pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 --index-url https://download.pytorch.org/whl/cu118
> ```

---

### 2) Dataset

This project uses the **Breast Ultrasound Images (BUSI) dataset**, originally presented in:

- W. Al‑Dhabyani, M. Gomaa, H. Khaled, and A. Fahmy, *Dataset of Breast Ultrasound Images*, **Data in Brief**, 28 (2020) 104863.  

**Folder layout expected by the scripts**  
- Images directory (default hardcoded): `../Breast Ultrasound Datasets/BUSI/images_with_normal/`  
- CSV files in repo root: `train.csv`, `test.csv` with columns:  
  - `filename` (e.g., `benign (1).png`)  
  - `label` in {`normal`, `benign`, `malignant`}  

If your paths are different, edit the constants/paths near the top of the scripts accordingly.

---

## 🧪 Usage (no CLI arguments)

> The current scripts **do not accept command‑line arguments**. They read **hardcoded paths** (CSV, dataset root, model path) defined near the top of each file. Open the file and change those constants if needed.

### 3) Training
Trains a ResNet‑50 classifier on BUSI and saves weights to `resnet50_busi.pth`:
```bash
python busi_classification.py
```

**Defaults inside the script (edit in file if needed):**
- CSVs: `train.csv`, `test.csv` (repo root)  
- Image root: `../Breast Ultrasound Datasets/BUSI/images_with_normal/`  
- Optimizer: Adam(lr=1e-4)  
- Input size: 224×224, ImageNet normalization

---

### 4) Adversarial One‑Pixel Attack
Generates one‑pixel adversarial examples and computes uncertainty metrics:

```bash
python uncertainty_onepixel.py
```

**Defaults inside the script (edit in file if needed):**
- `MODEL_PATH = "resnet50_busi.pth"`  
- Uses `test.csv` and the BUSI image root in the script  
- Produces per‑image uncertainty values (EKL, MI, PV, MP)

**Black‑pixel variant:**
```bash
python uncertainty_onepixel_black.py
```

---

### 5) Uncertainty Analysis
Summarizes uncertainty CSV produced by attack/evaluation:

```bash
python uncertainty_analysis.py
```

**Defaults inside the script (edit in file if needed):**
- Input file name: `onepixelblack_uncertainty_results_test_notfooled.csv`

---

## 📊 Results (from the paper)
- (Detailed results and figures will be included once the paper is online.)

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
