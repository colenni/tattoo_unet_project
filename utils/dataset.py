import os
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class TattooDataset(Dataset):
    def __init__(self, image_dir, mask_dir):
        self.image_dir = image_dir
        self.mask_dir = mask_dir

        # Sort to guarantee matching
        self.images = sorted(os.listdir(image_dir))

        self.transform = transforms.ToTensor()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image_name = self.images[idx]
        base_name = os.path.splitext(image_name)[0]

        img_path = os.path.join(self.image_dir, image_name)
        mask_path = os.path.join(self.mask_dir, base_name + ".png")

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        image = self.transform(image)
        mask = self.transform(mask)

        # Force binary mask
        mask = (mask > 0).float()

        return image, mask
