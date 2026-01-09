'''
Основные параметры обучения
'''
import os
import glob
import time
from PIL import Image

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, utils
from torch import amp
from tqdm import trange


IMAGE_FOLDER = r"C:\Users\Admin\Desktop\labs\DVDV\lab6\data\img_align_celeba"
DEVICE = "cuda"
Z_DIM = 128
BASE_CH = 64
BATCH_MAP = {4: 512, 8: 256, 16: 256, 32: 128, 64: 64}
STEPS_MAP = {4: 4000, 8: 8000, 16: 16000, 32: 20000, 64: 30000}
NUM_WORKERS = 2
PIN_MEMORY = True
SAMPLES_DIR = "outputs"


class SimpleImageDataset(Dataset):
    def __init__(self, root, transform):
        self.root = root
        self.transform = transform
        self.images = sorted(
            glob.glob(os.path.join(root, "*.jpg")) +
            glob.glob(os.path.join(root, "*.jpeg")) +
            glob.glob(os.path.join(root, "*.png"))
        )
        if len(self.images) == 0:
            raise RuntimeError(f"No images found in {root}")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img = Image.open(self.images[idx]).convert("RGB")
        return self.transform(img), 0


import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
        )
    def forward(self, x): 
        return self.net(x)

class ToRGB(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, 3, 1)
    def forward(self, x): 
        return self.conv(x)

class FromRGB(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(3, ch, 1)
    def forward(self, x): 
        return self.conv(x)

class Generator(nn.Module):
    def __init__(self, z_dim=64, base_ch=32):
        super().__init__()
        self.z_dim = z_dim
        self.base_ch = base_ch
        self.fc = nn.Sequential(
            nn.Linear(z_dim, base_ch * 4 * 4),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.blocks = nn.ModuleList([
            ConvBlock(base_ch, base_ch),
            ConvBlock(base_ch, base_ch),
            ConvBlock(base_ch, base_ch),
            ConvBlock(base_ch, base_ch)
        ])
        self.to_rgb = nn.ModuleList([ToRGB(base_ch) for _ in range(5)])
    
    def forward(self, z, stage, alpha):
        b = z.size(0)
        x = self.fc(z).view(b, self.base_ch, 4, 4)
        
        if stage == 0:
            return self.to_rgb[0](x)
        
        # Проходим через блоки, сохраняя промежуточный результат для fade-in
        for i in range(stage):
            if i == stage - 1 and alpha < 1.0:
                # Сохраняем x перед последним блоком для fade-in
                prev_x = x
            
            x = F.interpolate(x, scale_factor=2, mode='nearest')
            x = self.blocks[i](x)
        
        # Текущее RGB на полном разрешении
        curr = self.to_rgb[stage](x)
        
        # Fade-in: смешиваем с предыдущей стадией
        if alpha < 1.0 and stage > 0:
            # prev_x это x до последнего upsample (на предыдущем разрешении)
            # Применяем to_rgb предыдущей стадии и апсемплим
            prev = self.to_rgb[stage - 1](prev_x)
            prev = F.interpolate(prev, scale_factor=2, mode='nearest')
            return alpha * curr + (1.0 - alpha) * prev
        
        return curr

class Discriminator(nn.Module):
    def __init__(self, base_ch=32):
        super().__init__()
        self.base_ch = base_ch
        self.from_rgb = nn.ModuleList([FromRGB(base_ch) for _ in range(5)])
        self.blocks = nn.ModuleList([
            ConvBlock(base_ch, base_ch),
            ConvBlock(base_ch, base_ch),
            ConvBlock(base_ch, base_ch),
            ConvBlock(base_ch, base_ch)
        ])
        # Финальный блок для обработки 4x4
        self.final_block = ConvBlock(base_ch, base_ch)
        self.fc = nn.Linear(base_ch * 4 * 4, 1)
    
    def forward(self, x, stage, alpha):
        # FromRGB с fade-in
        if alpha < 1.0 and stage > 0:
            # Текущий путь: from_rgb -> первый блок -> downsample
            curr = self.from_rgb[stage](x)
            curr = self.blocks[stage - 1](curr)
            curr = F.avg_pool2d(curr, 2)
            
            # Предыдущий путь: downsample RGB -> from_rgb
            prev = F.avg_pool2d(x, 2)
            prev = self.from_rgb[stage - 1](prev)
            
            # Теперь размеры совпадают, смешиваем
            x = alpha * curr + (1.0 - alpha) * prev
            
            # Продолжаем через оставшиеся блоки
            for i in reversed(range(stage - 1)):
                x = self.blocks[i](x)
                x = F.avg_pool2d(x, 2)
        else:
            # Без fade-in: просто идём через все блоки
            x = self.from_rgb[stage](x)
            
            for i in reversed(range(stage)):
                x = self.blocks[i](x)
                x = F.avg_pool2d(x, 2)
        
        # Финальная обработка на 4x4
        x = self.final_block(x)
        
        # Flatten и классификация
        x = x.view(x.size(0), -1)
        return self.fc(x)


def get_transform(resolution):
    """Создает transform для конкретного разрешения"""
    return transforms.Compose([
        transforms.Resize(resolution),
        transforms.CenterCrop(resolution),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])


def main():
    torch.backends.cudnn.benchmark = True
    os.makedirs(SAMPLES_DIR, exist_ok=True)

    print("Using device:", DEVICE)

    G = Generator(Z_DIM, BASE_CH).to(DEVICE)
    D = Discriminator(BASE_CH).to(DEVICE)

    opt_G = torch.optim.Adam(G.parameters(), lr=1e-4, betas=(0.0, 0.99))
    opt_D = torch.optim.Adam(D.parameters(), lr=1e-4, betas=(0.0, 0.99))

    scaler = amp.GradScaler()

    fixed_z = torch.randn(16, Z_DIM, device=DEVICE)

    resolutions = [4, 8, 16, 32, 64]
    
    for stage, res in enumerate(resolutions):
        batch_size = BATCH_MAP.get(res, 8)
        steps = STEPS_MAP.get(res, 1000)

        # Создаем датасет и loader для текущего разрешения
        transform = get_transform(res)
        dataset = SimpleImageDataset(IMAGE_FOLDER, transform)
        
        # Выводим информацию только на первой стадии
        if stage == 0:
            print(f"Loaded {len(dataset)} images")
        
        loader = DataLoader(
            dataset, 
            batch_size=batch_size, 
            shuffle=True,
            num_workers=NUM_WORKERS, 
            pin_memory=PIN_MEMORY, 
            drop_last=True
        )

        print(f"\n=== Training {res}x{res} (batch={batch_size}, steps={steps}) ===")
        it = iter(loader)

        for step in trange(steps, desc=f"Stage {stage}"):
            # Вычисляем alpha: линейное увеличение за первую половину шагов
            alpha = min(1.0, step / max(1, (steps // 2)))

            # Получаем батч
            try:
                real, _ = next(it)
            except StopIteration:
                it = iter(loader)
                real, _ = next(it)

            real = real.to(DEVICE)
            z = torch.randn(real.size(0), Z_DIM, device=DEVICE)

            # Train D
            with amp.autocast(device_type="cuda" if DEVICE.startswith("cuda") else "cpu"):
                fake = G(z, stage, alpha)
                out_real = D(real, stage, alpha)
                out_fake = D(fake.detach(), stage, alpha)
                loss_D = nn.functional.softplus(out_fake).mean() + \
                         nn.functional.softplus(-out_real).mean()

            opt_D.zero_grad()
            scaler.scale(loss_D).backward()
            scaler.step(opt_D)

            # Train G
            with amp.autocast(device_type="cuda" if DEVICE.startswith("cuda") else "cpu"):
                fake = G(z, stage, alpha)
                out_fake = D(fake, stage, alpha)
                loss_G = nn.functional.softplus(-out_fake).mean()

            opt_G.zero_grad()
            scaler.scale(loss_G).backward()
            scaler.step(opt_G)

            scaler.update()

            # Сохраняем примеры
            if step % 500 == 0:
                with torch.no_grad():
                    sample = G(fixed_z, stage, 1.0)
                    utils.save_image(
                        (sample + 1) / 2.0, 
                        f"{SAMPLES_DIR}/stage{stage}_{res}x{res}_step{step:05d}.png", 
                        nrow=4
                    )
                    
                    # Дополнительно сохраняем с текущим alpha
                    if alpha < 1.0:
                        sample_alpha = G(fixed_z, stage, alpha)
                        utils.save_image(
                            (sample_alpha + 1) / 2.0,
                            f"{SAMPLES_DIR}/stage{stage}_{res}x{res}_step{step:05d}_alpha{alpha:.2f}.png",
                            nrow=4
                        )

    print("\n✓ Training finished! Check outputs folder for results.")
    
    # Сохраняем финальные модели
    torch.save(G.state_dict(), f"{SAMPLES_DIR}/generator_final.pth")
    torch.save(D.state_dict(), f"{SAMPLES_DIR}/discriminator_final.pth")
    print("✓ Models saved!")


if __name__ == "__main__":
    main()