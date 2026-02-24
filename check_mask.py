from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import os

mask_folder = "dataset/masks"

# Pick one mask
mask_name = os.listdir(mask_folder)[0]
print("Checking:", mask_name)

mask_path = os.path.join(mask_folder, mask_name)
mask = Image.open(mask_path)

# Show mask
plt.imshow(mask, cmap="gray")
plt.title("Mask Preview")
plt.colorbar()
plt.show()

# Check pixel values
mask_np = np.array(mask)
print("Unique pixel values:", np.unique(mask_np))