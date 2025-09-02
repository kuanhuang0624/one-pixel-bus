import os

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
import torch
import torch.nn as nn
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.transforms.functional import to_pil_image
import torchvision.transforms as T
import numpy as np
import random
from tqdm import tqdm

# ==== Device ====
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==== Model ====
model = resnet50(weights=ResNet50_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 3)
model = model.to(device)
model.load_state_dict(torch.load("resnet50_busi.pth"))
model.eval()

# ==== Dataset ====
label_map = {'normal': 0, 'benign': 1, 'malignant': 2}

class BUSIDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None):
        self.data = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path = os.path.join(self.root_dir, self.data.iloc[idx]['filename'])
        image = Image.open(img_path).convert('RGB')
        label = label_map[self.data.iloc[idx]['label']]
        if self.transform:
            image = self.transform(image)
        return image, label

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

train_dataset = BUSIDataset("train.csv", "../Breast Ultrasound Datasets/BUSI/images_with_normal", transform=transform)
test_dataset = BUSIDataset("test.csv", "../Breast Ultrasound Datasets/BUSI/images_with_normal", transform=transform)

train_loader = DataLoader(train_dataset, batch_size=1, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

# ==== Save folders ====
os.makedirs("black/train", exist_ok=True)
os.makedirs("black/test", exist_ok=True)
os.makedirs("black/train_npy", exist_ok=True)
os.makedirs("black/test_npy", exist_ok=True)

# ==== Convert to grayscale ====
to_gray = T.Grayscale(num_output_channels=1)

# ==== Parameters ====
PIXEL_BATCH = 128  # number of pixel modifications per batch

def unnormalize(tensor):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return tensor * std + mean
# ==== Core function ====
def evaluate_black_pixel(model, dataloader, dataset_name="Test", save_dir="black"):
    fooled_records = []
    notfooled_records = []
    correct_before = 0
    correct_after = 0
    total = len(dataloader.dataset)

    npy_dir = os.path.join(save_dir, f"{dataset_name.lower()}_npy")

    for i, (x, y) in enumerate(tqdm(dataloader, total=len(dataloader), desc=f"Processing {dataset_name}")):
        x, y = x.to(device), y.to(device)
        fname = dataloader.dataset.data.iloc[i]['filename']

        # Original prediction
        with torch.no_grad():
            pred = model(x).argmax(dim=1).item()

        if pred == y.item():
            correct_before += 1
        if pred != y.item():
            continue  # skip if already misclassified

        fooled = False
        coords_list = [(h, w) for h in range(224) for w in range(224)]

        # Process pixels in batches
        for start in range(0, len(coords_list), PIXEL_BATCH):
            batch_coords = coords_list[start:start + PIXEL_BATCH]
            batch_imgs = []

            for h, w in batch_coords:
                temp_img = x.clone()
                temp_img[0, :, h, w] = 0  # black out pixel
                batch_imgs.append(temp_img)

            batch_tensor = torch.cat(batch_imgs, dim=0).to(device)  # [B, C, H, W]

            with torch.no_grad():
                preds_mod = model(batch_tensor).argmax(dim=1).cpu()

            # Check each image in the batch
            for k, p in enumerate(preds_mod):
                if p.item() != y.item():
                    h, w = batch_coords[k]
                    coord = f"({w},{h})"
                    fooled_records.append([fname, coord, pred, p.item()])
                    # === Print successful fool information ===
                    print(f"[{dataset_name}] Fooled: {fname} | Pixel: {coord} | Before: {pred} | After: {p.item()}")
                    # === Save .npy (raw 224x224 tensor, normalized) ===
                    adv_tensor = batch_imgs[k][0].detach().cpu().numpy()
                    base_name = os.path.splitext(fname)[0]
                    np.save(os.path.join(npy_dir, base_name + ".npy"), adv_tensor)

                    # === Save PNG resized to original size ===
                    original_path = os.path.join(dataloader.dataset.root_dir, fname)
                    original_img = Image.open(original_path)
                    orig_w, orig_h = original_img.size

                    unnorm_img = unnormalize(batch_imgs[k][0].detach().cpu())
                    adv_img = to_pil_image(unnorm_img.clamp(0, 1))
                    adv_img = to_gray(adv_img)
                    adv_img = adv_img.resize((orig_w, orig_h), Image.BILINEAR)

                    save_path = os.path.join(save_dir, dataset_name.lower(), fname)
                    adv_img.save(save_path)

                    fooled = True
                    break  # stop checking pixels for this image

            if fooled:
                break  # break batch loop

        if not fooled:
            correct_after += 1

            # === Randomly select one pixel for non-fooled ===
            rand_h = random.randint(0, 223)
            rand_w = random.randint(0, 223)
            coord = f"({rand_w},{rand_h})"
            notfooled_records.append([fname, coord, pred, pred])

            temp_img = x.clone()
            temp_img[0, :, rand_h, rand_w] = 0

            # === Save .npy (raw 224x224 tensor, normalized) ===
            adv_tensor = temp_img[0].detach().cpu().numpy()
            base_name = os.path.splitext(fname)[0]
            np.save(os.path.join(npy_dir, base_name + ".npy"), adv_tensor)

            # === Save PNG resized to original size ===
            original_path = os.path.join(dataloader.dataset.root_dir, fname)
            original_img = Image.open(original_path)
            orig_w, orig_h = original_img.size

            unnorm_img = unnormalize(temp_img[0].detach().cpu())
            adv_img = to_pil_image(unnorm_img.clamp(0, 1))
            adv_img = to_gray(adv_img)
            adv_img = adv_img.resize((orig_w, orig_h), Image.BILINEAR)

            save_path = os.path.join(save_dir, dataset_name.lower(), fname)
            adv_img.save(save_path)

    acc_before = correct_before / total
    acc_after = correct_after / total

    print(f"\n {dataset_name} Accuracy BEFORE attack: {acc_before:.4f}")
    print(f" {dataset_name} Accuracy AFTER  attack: {acc_after:.4f}")
    print(f" Total images fooled: {len(fooled_records)}")
    print(f" Total images not fooled: {len(notfooled_records)}")

    return fooled_records, notfooled_records

# ==== Run ====
misclassified_train, notfooled_train = evaluate_black_pixel(model, train_loader, "Train")
misclassified_test, notfooled_test = evaluate_black_pixel(model, test_loader, "Test")

# ==== Save text results ====
# Fooled
with open("black/misclassified_train_black_pixel.txt", "w") as f:
    for fname, coord, pred_b, pred_a in misclassified_train:
        f.write(f"{fname}\t{coord}\t{pred_b}\t{pred_a}\n")

with open("black/misclassified_test_black_pixel.txt", "w") as f:
    for fname, coord, pred_b, pred_a in misclassified_test:
        f.write(f"{fname}\t{coord}\t{pred_b}\t{pred_a}\n")

# Not fooled
with open("black/notfooled_train_black_pixel.txt", "w") as f:
    for fname, coord, pred_b, pred_a in notfooled_train:
        f.write(f"{fname}\t{coord}\t{pred_b}\t{pred_a}\n")

with open("black/notfooled_test_black_pixel.txt", "w") as f:
    for fname, coord, pred_b, pred_a in notfooled_test:
        f.write(f"{fname}\t{coord}\t{pred_b}\t{pred_a}\n")
