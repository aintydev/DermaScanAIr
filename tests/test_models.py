import pytest
import torch
import torch.nn as nn

from api.model.models import get_models


@pytest.mark.parametrize(
    "torch_model", ["eff_b0", "resnet50", "convnext_tiny", "eff_v2s"]
)
def test_get_models_binary_output(torch_model):
    """Vérifie que chaque modèle renvoie une sortie de dimension 1 en binaire."""
    model = get_models(
        num_classes=2,
        freeze_backbone=True,
        pretrained=False,
        torch_model=torch_model,
    )
    dummy_input = torch.randn(2, 3, 224, 224)
    output = model(dummy_input)
    assert output.shape == (2, 1)


@pytest.mark.parametrize("num_classes, expected_shape", [(2, (2, 1)), (8, (2, 8))])
def test_get_models_multiclass_output(num_classes, expected_shape):
    """Vérifie la dimension de sortie pour la classification binaire et multi-classe."""
    model = get_models(
        num_classes=num_classes,
        freeze_backbone=True,
        pretrained=False,
        torch_model="eff_b0",
    )
    dummy_input = torch.randn(2, 3, 224, 224)
    output = model(dummy_input)
    assert output.shape == expected_shape


def test_freeze_backbone_behavior():
    """Vérifie le gel et le dégel des paramètres du backbone."""
    # Phase 1 : Backbone gelé
    model_frozen = get_models(num_classes=2, freeze_backbone=True, pretrained=False)
    trainable_params_frozen = [p for p in model_frozen.parameters() if p.requires_grad]
    # Seule la tête finale doit être réentraînable
    assert len(trainable_params_frozen) < len(list(model_frozen.parameters()))

    # Phase 2 : Backbone dégelé
    model_unfrozen = get_models(num_classes=2, freeze_backbone=False, pretrained=False)
    unfrozen_params = [p for p in model_unfrozen.parameters() if p.requires_grad]
    assert len(unfrozen_params) == len(list(model_unfrozen.parameters()))
