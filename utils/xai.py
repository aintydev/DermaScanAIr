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
        output = self.model(
            input_tensor
        )  # Forme [1, 1] pour une classification binaire

        # On cible le logit de sortie (score brut)
        score = output[0, 0]  # 0 car sortie binaire unique (probabilité de malignité)
        # score = output[0, output.argmax(dim=1)] # Exemple pour une classification multiclasse

        # 2. Backward pass pour calculer les gradients
        self.model.zero_grad()
        score.backward()

        # À ce stade, le hook s'est déclenché et self.gradients ne doit plus être None !
        if self.gradients is None:
            raise RuntimeError(
                "Les gradients n'ont pas été capturés. Vérifiez que le hook est bien enregistré sur target_layer."
            )

        # 3. Global Average Pooling sur les gradients (poids de chaque canal)
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)  # [1, C, 1, 1]

        # 4. Combinaison linéaire pondérée des cartes d'activation
        cam = torch.sum(weights * self.activations, dim=1)  # [1, Hauteur, Largeur]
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


def show_gradcam_on_image(img_path, heatmap, alpha=0.5):
    # Chargement de l'image originale
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))

    # Redimensionnement de la heatmap à la taille de l'image
    heatmap_resized = cv2.resize(heatmap, (224, 224))

    # Conversion de la heatmap en fausses couleurs (Jet colormap)
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    # Superposition pondérée
    superimposed = np.uint8(alpha * heatmap_color + (1 - alpha) * img)

    # Affichage côte à côte
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(img)
    plt.title("Image Originale")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(superimposed)
    plt.title("Grad-CAM (Zone d'attention du modèle)")
    plt.axis("off")
    plt.show()
