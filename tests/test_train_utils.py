import numpy as np
import pytest
import torch
import torch.nn as nn

from utils.train import EarlyStopping, build_criterion, fixer_seed


def test_fixer_seed_reproducibility():
    """Vérifie que la fixation de la seed produit des nombres aléatoires identiques."""
    fixer_seed(42)
    val1 = torch.randn(5)

    fixer_seed(42)
    val2 = torch.randn(5)

    assert torch.equal(val1, val2)


def test_early_stopping_max_mode():
    """Vérifie le déclenchement de l'arrêt anticipé en mode maximisation."""
    early_stop = EarlyStopping(patience=2, mode="max", delta=0.01)

    # Époque 1 : Amélioration (AUC = 0.80)
    early_stop(0.80)
    assert not early_stop.early_stop
    assert early_stop.counter == 0

    # Époque 2 : Pas d'amélioration (AUC = 0.805 < 0.80 + 0.01)
    early_stop(0.805)
    assert not early_stop.early_stop
    assert early_stop.counter == 1

    # Époque 3 : Pas d'amélioration (counter atteint patience=2)
    early_stop(0.79)
    assert early_stop.early_stop


def test_build_criterion_binary_weighted():
    """Vérifie l'instanciation de BCEWithLogitsLoss avec un pos_weight adapté au déséquilibre."""
    labels = np.array([0, 0, 0, 0, 1])  # 4 bénins, 1 malin -> pos_weight = 4.0
    criterion = build_criterion(labels, num_classes=2, use_class_weights=True)

    assert isinstance(criterion, nn.BCEWithLogitsLoss)
    assert criterion.pos_weight is not None
    assert torch.isclose(criterion.pos_weight, torch.tensor([4.0]))


def test_build_criterion_multiclass():
    """Vérifie l'instanciation de CrossEntropyLoss avec pondération des classes."""
    labels = np.array([0, 0, 1, 2])
    criterion = build_criterion(labels, num_classes=3, use_class_weights=True)

    assert isinstance(criterion, nn.CrossEntropyLoss)
    assert criterion.weight is not None
    assert len(criterion.weight) == 3
