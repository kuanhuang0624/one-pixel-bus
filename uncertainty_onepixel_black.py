import os
import torch
import torch.nn as nn
import pandas as pd
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet50, ResNet50_Weights
from uncertainty import ekl, mi, pv, mp
import numpy as np
from collections import OrderedDict

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "resnet50_busi.pth"
IMAGE_DIR = "../Breast Ultrasound Datasets/BUSI/images_with_normal"
ATTACKED_NPY_TEST = "./black/test_npy"
NUM_SAMPLES = 1000
BNN = False

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

class SingleImageDataset(Dataset):
    def __init__(self, image_tensor):
        self.image_tensor = image_tensor

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        return self.image_tensor, 0  # dummy label

def load_image(path):
    image = Image.open(path).convert('RGB')
    image = transform(image)
    return image.unsqueeze(0)

def load_npy(path):
    arr = np.load(path)  # [3,224,224]
    tensor = torch.tensor(arr, dtype=torch.float32).unsqueeze(0)
    return tensor

def compute_uncertainties(model, image_tensor):
    dataset = SingleImageDataset(image_tensor.squeeze(0))
    loader = DataLoader(dataset, batch_size=1)
    ekl_val = ekl(model, loader, NUM_SAMPLES, BNN)[0]
    mi_val = mi(model, loader, NUM_SAMPLES, BNN)[0]
    pv_val = pv(model, loader, NUM_SAMPLES, BNN)[0]
    mp_val = mp(model, loader)[0]
    return ekl_val, mi_val, pv_val, mp_val

# ==== Model with dropout ====
model = resnet50(weights=ResNet50_Weights.DEFAULT)
num_features = model.fc.in_features
model.fc = nn.Sequential(
    nn.Dropout(p=0.5),
    nn.Linear(num_features, 3)
)

# Remap state dict keys for dropout Sequential
state_dict = torch.load(MODEL_PATH, map_location=device)
new_state_dict = OrderedDict()
for k, v in state_dict.items():
    if k == 'fc.weight':
        new_state_dict['fc.1.weight'] = v
    elif k == 'fc.bias':
        new_state_dict['fc.1.bias'] = v
    else:
        new_state_dict[k] = v

model.load_state_dict(new_state_dict)
model.to(device)
model.eval()

# Keep dropout active for MC-Dropout
def enable_dropout(model):
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
enable_dropout(model)

# ==== Fooled Test Set ====
fooled_txt = "./black/misclassified_test_black_pixel.txt"
fooled_results = []

with open(fooled_txt, "r") as f:
    lines = f.readlines()
fooled_files = [line.strip().split("\t")[0] for line in lines]

for filename in tqdm(fooled_files, desc="Processing Fooled Test Set"):
    clean_path = os.path.join(IMAGE_DIR, filename)
    adv_npy_path = os.path.join(ATTACKED_NPY_TEST, os.path.splitext(filename)[0] + ".npy")

    if not os.path.exists(clean_path) or not os.path.exists(adv_npy_path):
        print(f"Skipping missing file: {filename}")
        continue

    try:
        clean_tensor = load_image(clean_path)
        adv_tensor = load_npy(adv_npy_path)

        ekl_b, mi_b, pv_b, mp_b = compute_uncertainties(model, clean_tensor)
        ekl_a, mi_a, pv_a, mp_a = compute_uncertainties(model, adv_tensor)

        fooled_results.append({
            "filename": filename,
            "ekl_before": ekl_b, "ekl_after": ekl_a,
            "mi_before": mi_b, "mi_after": mi_a,
            "pv_before": pv_b, "pv_after": pv_a,
            "mp_before": mp_b, "mp_after": mp_a,
        })
    except Exception as e:
        print(f"Error processing {filename}: {e}")

df_fooled = pd.DataFrame(fooled_results)
df_fooled.to_csv("onepixelblack_uncertainty_results_test_fooled.csv", index=False)

# ==== Not Fooled Test Set ====
notfooled_txt = "./black/notfooled_test_black_pixel.txt"
notfooled_results = []

with open(notfooled_txt, "r") as f:
    lines = f.readlines()
notfooled_files = [line.strip().split("\t")[0] for line in lines]

for filename in tqdm(notfooled_files, desc="Processing Not Fooled Test Set"):
    clean_path = os.path.join(IMAGE_DIR, filename)
    adv_npy_path = os.path.join(ATTACKED_NPY_TEST, os.path.splitext(filename)[0] + ".npy")

    if not os.path.exists(clean_path) or not os.path.exists(adv_npy_path):
        print(f"Skipping missing file: {filename}")
        continue

    try:
        clean_tensor = load_image(clean_path)
        adv_tensor = load_npy(adv_npy_path)

        ekl_b, mi_b, pv_b, mp_b = compute_uncertainties(model, clean_tensor)
        ekl_a, mi_a, pv_a, mp_a = compute_uncertainties(model, adv_tensor)

        notfooled_results.append({
            "filename": filename,
            "ekl_before": ekl_b, "ekl_after": ekl_a,
            "mi_before": mi_b, "mi_after": mi_a,
            "pv_before": pv_b, "pv_after": pv_a,
            "mp_before": mp_b, "mp_after": mp_a,
        })
    except Exception as e:
        print(f"Error processing {filename}: {e}")

df_notfooled = pd.DataFrame(notfooled_results)
df_notfooled.to_csv("onepixelblack_uncertainty_results_test_notfooled.csv", index=False)
