import torch
from models.unet import UNet
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import os
import random
import numpy as np

device = torch.device("cpu")

# -----------------------------
# Load Model
# -----------------------------
model = UNet().to(device)
model.load_state_dict(torch.load("checkpoints/unet_epoch50.pth", map_location=device))
model.eval()

# -----------------------------
# Transform (Add normalization if used in training)
# -----------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    # Uncomment if you used normalization in training:
    # transforms.Normalize(mean=[0.5,0.5,0.5],
    #                      std=[0.5,0.5,0.5])
])

# -----------------------------
# Pick Random Image
# -----------------------------
image_folder = "dataset/images"
image_list = os.listdir(image_folder)
image_name = random.choice(image_list)

print("Testing on:", image_name)

img_path = os.path.join(image_folder, image_name)
img = Image.open(img_path).convert("RGB")

img_tensor = transform(img).unsqueeze(0).to(device)

# -----------------------------
# Prediction
# -----------------------------
with torch.no_grad():
    output = model(img_tensor)

    # Convert logits → probabilities
    prob_mask = torch.sigmoid(output)

    # Debug range
    print("Min/Max probability:",
          prob_mask.min().item(),
          prob_mask.max().item())

    # Threshold
    threshold = 0.5   # Try 0.5 first
    pred_mask = (prob_mask > threshold).float()

# -----------------------------
# Convert for display
# -----------------------------
prob_mask_np = prob_mask.squeeze().cpu().numpy()
pred_mask_np = pred_mask.squeeze().cpu().numpy()

# -----------------------------
# Visualization
# -----------------------------
plt.figure(figsize=(15,5))

plt.subplot(1,4,1)
plt.imshow(img)
plt.title("Original")
plt.axis("off")

plt.subplot(1,4,2)
plt.imshow(prob_mask_np, cmap="gray")
plt.title("Raw Probability")
plt.axis("off")

plt.subplot(1,4,3)
plt.imshow(pred_mask_np, cmap="gray")
plt.title(f"Thresholded ({threshold})")
plt.axis("off")

plt.subplot(1,4,4)
plt.hist(prob_mask_np.flatten(), bins=50)
plt.title("Probability Distribution")

plt.tight_layout()
plt.show()

