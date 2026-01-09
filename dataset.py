import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class ImageFolderDataset(Dataset):
    def __init__(self, root, resolution):
        self.files = []
        for file in os.listdir(root):
            if file.lower().endswith((".jpg", ".png", ".jpeg")):
                self.files.append(os.path.join(root, file))

        self.transform = transforms.Compose([
            transforms.Resize((resolution, resolution)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5],
                                 [0.5, 0.5, 0.5])
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        img = Image.open(self.files[index]).convert("RGB")
        return self.transform(img)


def get_dataloader(path, resolution, batch_size):
    dataset = ImageFolderDataset(path, resolution)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,   # для Windows
        drop_last=True
    )
