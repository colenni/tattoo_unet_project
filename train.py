import os
import torch
from torch.utils.data import DataLoader
from models.unet import UNet
from utils.dataset import TattooDataset
from utils.losses import combined_loss
from tqdm import tqdm

# Settings
device = torch.device("cpu")
epochs = 50
batch_size = 1

# Dataset
dataset = TattooDataset("dataset/images", "dataset/masks")
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# Model
model = UNet().to(device)

# Optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# Checkpoints folder
os.makedirs("checkpoints", exist_ok=True)

# Resume from checkpoint if exists
start_epoch = 0
ckpts = sorted(os.listdir("checkpoints"))
if ckpts:
    latest_ckpt = ckpts[-1]
    print(f"Resuming from {latest_ckpt}")
    model.load_state_dict(torch.load(os.path.join("checkpoints", latest_ckpt)))
    start_epoch = int(latest_ckpt.split("epoch")[1].split(".")[0])

# Training loop
for epoch in range(start_epoch, epochs):
    model.train()
    epoch_loss = 0

    for images, masks in tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}"):
        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images)

        # 🔥 CRITICAL FIX
        outputs = torch.sigmoid(outputs)

        # Debug output range
        print("Min/Max:", outputs.min().item(), outputs.max().item())

        loss = combined_loss(outputs, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(loader)
    print(f"\nEpoch [{epoch+1}/{epochs}] Loss: {avg_loss:.4f}")

    torch.save(model.state_dict(), f"checkpoints/unet_epoch{epoch+1}.pth")

print("\n✅ Training complete!")

