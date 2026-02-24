import torch
import cv2
import numpy as np
from models.unet import UNet
import torchvision.transforms as transforms
from PIL import Image

device = torch.device("cpu")

model = UNet().to(device)
model.load_state_dict(torch.load("tattoo_unet_cpu.pth"))
model.eval()

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

image = Image.open("test.jpg").convert("RGB")
input_tensor = transform(image).unsqueeze(0).to(device)

with torch.no_grad():
    output = model(input_tensor)

mask = output.squeeze().cpu().numpy()
mask = (mask > 0.5).astype(np.uint8) * 255

cv2.imwrite("predicted_mask.png", mask)
print("Prediction saved.")
