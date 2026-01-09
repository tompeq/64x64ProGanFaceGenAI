"""
Скрипт для генерации новых изображений из обученной ProGAN модели
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import utils
import argparse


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


def generate_images(
    model_path="outputs/generator_final.pth",
    output_path="generated_faces.png",
    num_images=16,
    stage=4,
    device="cuda",
    z_dim=64,
    base_ch=32,
    seed=None
):
    """
    Генерирует изображения из обученной модели
    
    Args:
        model_path: путь к весам генератора
        output_path: куда сохранить результат
        num_images: количество изображений (должно быть квадратом числа)
        stage: стадия модели (0-4, соответствует 4x4, 8x8, 16x16, 32x32, 64x64)
        device: cuda или cpu
        z_dim: размерность латентного вектора
        base_ch: базовое количество каналов
        seed: random seed для воспроизводимости
    """
    
    if seed is not None:
        torch.manual_seed(seed)
        if device == "cuda":
            torch.cuda.manual_seed(seed)
    
    # Загружаем модель
    print(f"Загрузка модели из {model_path}...")
    G = Generator(z_dim, base_ch).to(device)
    
    if not os.path.exists(model_path):
        print(f"Ошибка: файл {model_path} не найден!")
        print("Сначала запустите обучение: python train.py")
        return
    
    G.load_state_dict(torch.load(model_path, map_location=device))
    G.eval()
    
    resolution = 4 * (2 ** stage)
    print(f"Генерация {num_images} изображений {resolution}x{resolution}...")
    
    # Генерируем изображения
    with torch.no_grad():
        z = torch.randn(num_images, z_dim, device=device)
        generated = G(z, stage, alpha=1.0)
        
        # Нормализуем из [-1, 1] в [0, 1]
        generated = (generated + 1) / 2.0
        
        # Вычисляем nrow (корень квадратный из num_images)
        nrow = int(num_images ** 0.5)
        
        # Сохраняем
        utils.save_image(generated, output_path, nrow=nrow, padding=2)
    
    print(f"✓ Изображения сохранены в {output_path}")


def interpolate_latent_space(
    model_path="outputs/generator_final.pth",
    output_dir="interpolations",
    steps=10,
    stage=4,
    device="cuda",
    z_dim=64,
    base_ch=32
):
    """
    Создает интерполяцию между двумя точками в латентном пространстве
    """
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Загрузка модели из {model_path}...")
    G = Generator(z_dim, base_ch).to(device)
    G.load_state_dict(torch.load(model_path, map_location=device))
    G.eval()
    
    resolution = 4 * (2 ** stage)
    print(f"Создание интерполяции с {steps} шагами для {resolution}x{resolution}...")
    
    with torch.no_grad():
        # Две случайные точки
        z1 = torch.randn(1, z_dim, device=device)
        z2 = torch.randn(1, z_dim, device=device)
        
        interpolations = []
        
        # Создаем интерполяцию
        for i in range(steps):
            alpha = i / (steps - 1)
            z_interp = (1 - alpha) * z1 + alpha * z2
            
            img = G(z_interp, stage, alpha=1.0)
            img = (img + 1) / 2.0
            interpolations.append(img)
        
        # Сохраняем все как одну строку
        interpolations = torch.cat(interpolations, dim=0)
        utils.save_image(
            interpolations, 
            f"{output_dir}/interpolation_{resolution}x{resolution}.png", 
            nrow=steps, 
            padding=2
        )
    
    print(f"✓ Интерполяция сохранена в {output_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Генерация изображений из ProGAN")
    parser.add_argument("--mode", type=str, default="generate", 
                       choices=["generate", "interpolate"],
                       help="Режим: generate или interpolate")
    parser.add_argument("--model", type=str, default="outputs/generator_final.pth",
                       help="Путь к модели генератора")
    parser.add_argument("--output", type=str, default="generated_faces.png",
                       help="Путь для сохранения результата")
    parser.add_argument("--num", type=int, default=16,
                       help="Количество изображений для генерации")
    parser.add_argument("--stage", type=int, default=4,
                       help="Стадия модели (0=4x4, 1=8x8, 2=16x16, 3=32x32, 4=64x64)")
    parser.add_argument("--device", type=str, default="cuda",
                       choices=["cuda", "cpu"],
                       help="Устройство для генерации")
    parser.add_argument("--seed", type=int, default=None,
                       help="Random seed для воспроизводимости")
    parser.add_argument("--steps", type=int, default=10,
                       help="Количество шагов для интерполяции")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("ProGAN - Генерация изображений")
    print("=" * 60)
    
    if args.mode == "generate":
        generate_images(
            model_path=args.model,
            output_path=args.output,
            num_images=args.num,
            stage=args.stage,
            device=args.device,
            seed=args.seed
        )
    elif args.mode == "interpolate":
        interpolate_latent_space(
            model_path=args.model,
            output_dir=os.path.dirname(args.output) or "interpolations",
            steps=args.steps,
            stage=args.stage,
            device=args.device
        )
    
    print("=" * 60)
    print("✓ Готово!")
    print("=" * 60)


if __name__ == "__main__":
    # Если запущено без аргументов, используем дефолтные настройки
    import sys
    if len(sys.argv) == 1:
        print("=" * 60)
        print("ProGAN - Генерация изображений (дефолтный режим)")
        print("=" * 60)
        print("\nИспользование с параметрами:")
        print("  python generate.py --mode generate --num 25 --stage 4")
        print("  python generate.py --mode interpolate --steps 15")
        print("\nЗапуск с дефолтными настройками...\n")
        
        generate_images()
    else:
        main()