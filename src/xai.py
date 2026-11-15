import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision import transforms


class GradCAM:

  def __init__(self, model, target_layer):
    self.model = model
    self.target_layer = target_layer
    self.gradients = None
    self.activations = None

    # Enregistrement des hooks pour capturer activations et gradients
    self.target_layer.register_forward_hook(self.save_activation)
    self.target_layer.register_full_backward_hook(self.save_gradient)

  def save_activation(self, module, input, output):
    self.activations = output.detach()

  def save_gradient(self, module, grad_input, grad_output):
    self.gradients = grad_output[0].detach()

  def generate_heatmap(self, input_tensor):
    self.model.eval()

    # 1. Forward pass
    output = self.model(input_tensor)  # Forme [1, 1] pour une classification binaire

    # On cible le logit de sortie (score brut)
    score = output[
        0, 0
    ]  # 0 car sortie binaire unique (probabilité de malignité)

    # 2. Backward pass pour calculer les gradients
    self.model.zero_grad()
    score.backward()

    # 3. Global Average Pooling sur les gradients (poids de chaque canal)
    weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)  # [1, C, 1, 1]

    # 4. Combinaison linéaire pondérée des cartes d'activation
    cam = torch.sum(
        weights * self.activations, dim=1
    )  # [1, Hauteur, Largeur]
    cam = cam.squeeze(0)  # [Hauteur, Largeur]

    # 5. Application d'un ReLU pour ne garder que les contributions positives
    cam = torch.relu(cam)

    # 6. Normalisation entre 0 et 1 pour l'affichage
    cam = cam.cpu().numpy()
    if cam.max() > 0:
      cam = (cam - cam.min()) / (cam.max() - cam.min())
    else:
      cam = np.zeros_like(cam)

    return cam