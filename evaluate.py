import torch
from torch.utils.data import DataLoader
from models.unet import UNet
from utils.dataset import TattooDataset
from utils.metrics import iou_score

device = torch.device("cpu")

model = UNet().to(device)
model.load_state_dict(torch.load("tattoo_unet_cpu.pth"))
model.eval()

dataset = TattooDataset("dataset/images", "dataset/masks")
loader = DataLoader(dataset, batch_size=1)

total_iou = 0

with torch.no_grad():
    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images)
        total_iou += iou_score(outputs, masks)

print("Average IoU:", total_iou / len(loader))
