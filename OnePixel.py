import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights
import torchattacks
import pandas as pd
import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.transforms.functional import to_pil_image
import torchvision.transforms as T
import numpy as np

# ==== Device ====
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==== Load Model ====
model = resnet50(weights=ResNet50_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 3)
model = model.to(device)
model.load_state_dict(torch.load("resnet50_busi.pth"))
model.eval()

# ==== Attack ====
attack = torchattacks.OnePixel(model, pixels=1)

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

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# ==== Output directories ====
os.makedirs("attacked_images/train", exist_ok=True)
os.makedirs("attacked_images/test", exist_ok=True)

# Reverse normalization
def unnormalize(tensor):
    mean = torch.tensor([0.485, 0.456, 0.406], device=tensor.device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=tensor.device).view(3, 1, 1)
    return tensor * std + mean

to_gray = T.Grayscale(num_output_channels=1)

# ==== Evaluation Function ====
def evaluate_attack(model, dataloader, dataset_name="Test", save_dir="attacked_images"):
    attack = torchattacks.OnePixel(model, pixels=1)
    model.eval()

    correct_before, correct_after = 0, 0
    misclassified_after_attack = []
    not_fooled_list = []

    npy_dir = os.path.join(save_dir, f"{dataset_name.lower()}_npy")
    os.makedirs(npy_dir, exist_ok=True)

    for i, (x, y) in enumerate(dataloader):
        x, y = x.to(device), y.to(device)

        # Prediction before attack
        with torch.no_grad():
            pred = model(x).argmax(dim=1)

        # Apply attack
        x_adv = attack(x, y)

        # Prediction after attack
        with torch.no_grad():
            pred_adv = model(x_adv).argmax(dim=1)

        for j in range(len(y)):
            idx = i * dataloader.batch_size + j
            fname = dataloader.dataset.data.iloc[idx]['filename']

            # Save npy for all images
            adv_tensor = x_adv[j].detach().cpu().numpy()
            npy_path = os.path.join(npy_dir, fname.replace('.png', '.npy'))
            np.save(npy_path, adv_tensor)

            # Load original for pixel mapping
            original_path = os.path.join(dataloader.dataset.root_dir, fname)
            original_img = Image.open(original_path)
            orig_w, orig_h = original_img.size

            if pred[j] == y[j] and pred_adv[j] != y[j]:
                # Fooled images (correct → wrong)
                diff = (x_adv[j].detach().cpu() - x[j].detach().cpu()).abs()
                diff_sum = diff.sum(dim=0)
                changed_idx = torch.nonzero(diff_sum > 1e-6, as_tuple=False)

                if changed_idx.shape[0] > 0:
                    y_224, x_224 = changed_idx[0].numpy()
                    mapped_x = max(0, min(int(x_224 * orig_w / 224), orig_w - 1))
                    mapped_y = max(0, min(int(y_224 * orig_h / 224), orig_h - 1))
                    changed_pixel_coord = f"({mapped_x},{mapped_y})"
                else:
                    changed_pixel_coord = "None"

                misclassified_after_attack.append([fname, changed_pixel_coord, int(pred[j].cpu()), int(pred_adv[j].cpu())])
            else:
                # Not fooled
                not_fooled_list.append([fname, int(pred[j].cpu()), int(pred_adv[j].cpu())])

            # Save attacked image (grayscale, resized to original)
            adv_img = unnormalize(x_adv[j].detach().cpu())
            adv_img = to_pil_image(adv_img.clamp(0, 1))
            adv_img = to_gray(adv_img)
            adv_img = adv_img.resize(original_img.size, Image.BILINEAR)

            save_path = os.path.join(save_dir, dataset_name.lower(), fname)
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            adv_img.save(save_path)

        correct_before += (pred == y).sum().item()
        correct_after += (pred_adv == y).sum().item()

    total = len(dataloader.dataset)
    acc_before = correct_before / total
    acc_after = correct_after / total

    print(f"\n {dataset_name} Accuracy BEFORE attack: {acc_before:.4f}")
    print(f" {dataset_name} Accuracy AFTER  attack: {acc_after:.4f}")
    print(f" Total images fooled: {len(misclassified_after_attack)}")

    return misclassified_after_attack, not_fooled_list

# ==== Run attack ====
misclassified_train, not_fooled_train = evaluate_attack(model, train_loader, "Train")
misclassified_test, not_fooled_test = evaluate_attack(model, test_loader, "Test")

# ==== Save results ====
# Fooled images
with open("misclassified_train_one_pixel.txt", "w") as f:
    for fname, coord, pred_b, pred_a in misclassified_train:
        f.write(f"{fname}\t{coord}\t{pred_b}\t{pred_a}\n")

with open("misclassified_test_one_pixel.txt", "w") as f:
    for fname, coord, pred_b, pred_a in misclassified_test:
        f.write(f"{fname}\t{coord}\t{pred_b}\t{pred_a}\n")

# Not fooled images
with open("not_fooled_train_one_pixel.txt", "w") as f:
    for fname, pred_b, pred_a in not_fooled_train:
        f.write(f"{fname}\t{pred_b}\t{pred_a}\n")

with open("not_fooled_test_one_pixel.txt", "w") as f:
    for fname, pred_b, pred_a in not_fooled_test:
        f.write(f"{fname}\t{pred_b}\t{pred_a}\n")
