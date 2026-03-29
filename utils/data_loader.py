import os, json
import cv2

from torch.utils.data import Dataset

import albumentations as A
from albumentations.pytorch import transforms


class COCOTrafficDataset(Dataset):
    def __init__(self, root_dir, subset, transform=None):
        self.root_dir = os.path.join(root_dir, subset)
        self.transform = transform
        
        # Load COCO JSON
        json_path = os.path.join(self.root_dir, "_annotations.coco.json")
        with open(json_path, 'r') as f:
            self.coco_data = json.load(f)
        self.images = self.coco_data['images']

        # Map image_id to annotations
        self.img_id_to_ann = {img['id']: [] for img in self.images}
        for ann in self.coco_data['annotations']:
            self.img_id_to_ann[ann['image_id']].append(ann)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_info = self.images[idx]
        img_path = os.path.join(self.root_dir, img_info['file_name'])
        
        # Read image
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Get labels
        anns = self.img_id_to_ann[img_info['id']]
        user_label = anns[0]['category_id'] if len(anns) > 0 else 0
        
        weather_label = 0 # Dummy: Sunny
        anomaly_label = 1 if user_label == 12 else 0 # Example: If category 12 (worker) is present, flag as caution

        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']

        return image, user_label, weather_label, anomaly_label

def get_transforms(img_size=224):
    return A.Compose([
        A.Resize(img_size, img_size),
        A.RandomBrightnessContrast(p=0.5),
        A.Normalize(),
        transforms.ToTensorV2()
    ])
