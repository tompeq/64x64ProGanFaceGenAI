"""
Скрипт для визуализации результатов обучения ProGAN
"""
import os
import glob
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np


def visualize_training_progress(outputs_dir="outputs"):
    """Визуализирует прогресс обучения по стадиям"""
    
    # Находим все изображения
    images = sorted(glob.glob(os.path.join(outputs_dir, "*.png")))
    
    if not images:
        print(f"Изображения не найдены в {outputs_dir}")
        return
    
    # Группируем по стадиям
    stages = {0: [], 1: [], 2: [], 3: [], 4: []}
    
    for img_path in images:
        filename = os.path.basename(img_path)
        if "stage" in filename:
            stage = int(filename.split("stage")[1].split("_")[0])
            if stage in stages:
                stages[stage].append(img_path)
    
    # Создаем визуализацию для каждой стадии
    for stage, stage_images in stages.items():
        if not stage_images:
            continue
            
        res = 4 * (2 ** stage)
        print(f"\n=== Stage {stage}: {res}×{res} ===")
        print(f"Найдено изображений: {len(stage_images)}")
        
        # Берем до 6 изображений для визуализации
        selected = stage_images[::max(1, len(stage_images)//6)][:6]
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle(f"Stage {stage}: {res}×{res} - Прогресс обучения", fontsize=16)
        
        for idx, img_path in enumerate(selected):
            row = idx // 3
            col = idx % 3
            
            img = Image.open(img_path)
            axes[row, col].imshow(img)
            axes[row, col].axis('off')
            
            # Извлекаем номер шага из имени файла
            filename = os.path.basename(img_path)
            if "step" in filename:
                step = filename.split("step")[1].split("_")[0]
                alpha_info = ""
                if "alpha" in filename:
                    alpha = filename.split("alpha")[1].split(".")[0]
                    alpha_info = f" (α={alpha})"
                axes[row, col].set_title(f"Step {step}{alpha_info}", fontsize=10)
        
        # Скрываем пустые subplots
        for idx in range(len(selected), 6):
            row = idx // 3
            col = idx % 3
            axes[row, col].axis('off')
        
        plt.tight_layout()
        plt.savefig(f"{outputs_dir}/progress_stage{stage}.png", dpi=150, bbox_inches='tight')
        print(f"✓ Сохранено: progress_stage{stage}.png")
        plt.close()


def compare_all_stages(outputs_dir="outputs", step=0):
    """Сравнивает все стадии на определенном шаге"""
    
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    fig.suptitle(f"Сравнение всех стадий (step {step})", fontsize=16)
    
    resolutions = [4, 8, 16, 32, 64]
    
    for stage, res in enumerate(resolutions):
        # Ищем изображение для этой стадии и шага
        pattern = f"stage{stage}_{res}x{res}_step{step:05d}.png"
        img_path = os.path.join(outputs_dir, pattern)
        
        if os.path.exists(img_path):
            img = Image.open(img_path)
            axes[stage].imshow(img)
            axes[stage].set_title(f"{res}×{res}", fontsize=12)
        else:
            axes[stage].text(0.5, 0.5, "Нет данных", 
                           ha='center', va='center', transform=axes[stage].transAxes)
            axes[stage].set_title(f"{res}×{res}", fontsize=12)
        
        axes[stage].axis('off')
    
    plt.tight_layout()
    plt.savefig(f"{outputs_dir}/comparison_step{step:05d}.png", dpi=150, bbox_inches='tight')
    print(f"\n✓ Сохранено: comparison_step{step:05d}.png")
    plt.close()


def create_final_summary(outputs_dir="outputs"):
    """Создает финальную сводку лучших результатов"""
    
    stages = [0, 1, 2, 3, 4]
    resolutions = [4, 8, 16, 32, 64]
    
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    fig.suptitle("ProGAN - Финальные результаты всех стадий", fontsize=16, fontweight='bold')
    
    for stage, res in zip(stages, resolutions):
        # Ищем последнее изображение для этой стадии
        pattern = f"stage{stage}_{res}x{res}_*.png"
        images = sorted(glob.glob(os.path.join(outputs_dir, pattern)))
        
        # Берем последнее (не alpha версию)
        final_images = [img for img in images if "alpha" not in img]
        
        if final_images:
            img = Image.open(final_images[-1])
            axes[stage].imshow(img)
            axes[stage].set_title(f"Stage {stage}\n{res}×{res}", fontsize=12, fontweight='bold')
        else:
            axes[stage].text(0.5, 0.5, "В процессе...", 
                           ha='center', va='center', transform=axes[stage].transAxes)
            axes[stage].set_title(f"Stage {stage}\n{res}×{res}", fontsize=12)
        
        axes[stage].axis('off')
    
    plt.tight_layout()
    plt.savefig(f"{outputs_dir}/final_summary.png", dpi=200, bbox_inches='tight')
    print(f"\n✓ Сохранено: final_summary.png")
    plt.close()


def main():
    print("=" * 60)
    print("ProGAN - Визуализация результатов обучения")
    print("=" * 60)
    
    outputs_dir = "outputs"
    
    if not os.path.exists(outputs_dir):
        print(f"\nОшибка: папка {outputs_dir} не найдена!")
        print("Запустите сначала обучение: python train.py")
        return
    
    print("\n1. Создание прогресса по стадиям...")
    visualize_training_progress(outputs_dir)
    
    print("\n2. Сравнение стадий на шаге 0...")
    compare_all_stages(outputs_dir, step=0)
    
    print("\n3. Создание финальной сводки...")
    create_final_summary(outputs_dir)
    
    print("\n" + "=" * 60)
    print("✓ Визуализация завершена!")
    print("=" * 60)
    print(f"\nВсе изображения сохранены в папке: {outputs_dir}/")
    print("\nСгенерированные файлы:")
    print("  - progress_stage0.png ... progress_stage4.png")
    print("  - comparison_step00000.png")
    print("  - final_summary.png")


if __name__ == "__main__":
    main()