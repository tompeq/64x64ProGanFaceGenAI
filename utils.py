import os
import torch
from torchvision.utils import save_image

#Сохраняет семплы в время обучения
def save_samples(G, z, stage, alpha, path):
    os.makedirs(path, exist_ok=True)
    with torch.no_grad():
        imgs = G(z, stage, alpha)
        imgs = (imgs + 1) / 2
        save_image(imgs, f"{path}/stage_{stage}_alpha_{alpha:.2f}.png", nrow=4)
