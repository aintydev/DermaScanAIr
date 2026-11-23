import importlib
from pathlib import Path
import src.dermascanair.constants as constants


def test_diag_cols_and_malignant_consistency():
    """Vérifie la cohérence des classes diagnostiques ISIC 2019 et de leurs mappings."""
    assert len(constants.DIAG_COLS) == 8
    assert len(constants.CLASSE_FR_PATIENT) == 8

    # Chaque code diagnostique doit avoir une traduction française
    for code in constants.DIAG_COLS:
        assert code in constants.CLASSE_FR_PATIENT

    # Les indices malignes doivent pointer exactement vers les classes de DIAG_MALIN
    malignant_from_idx = [constants.DIAG_COLS[i] for i in constants.CLASSE_MALIGNES]
    assert malignant_from_idx == constants.DIAG_MALIN


def test_env_variables_override_paths(monkeypatch, tmp_path):
    """Vérifie que les variables d'environnement surchargent bien les chemins par défaut."""
    custom_dataset = tmp_path / "CustomData"
    custom_binary = tmp_path / "models" / "custom_binary.pth"
    custom_multi = tmp_path / "models" / "custom_multi.pth"

    monkeypatch.setenv("DATASET_PATH", str(custom_dataset))
    monkeypatch.setenv("MODEL_BINARY_PATH", str(custom_binary))
    monkeypatch.setenv("MODEL_MULTI_PATH", str(custom_multi))

    # Rechargement du module pour appliquer les variables d'environnement
    reloaded = importlib.reload(constants)

    assert reloaded.DATASET_PATH == Path(custom_dataset)
    assert reloaded.best_binary_model_full == Path(custom_binary)
    assert reloaded.best_multi_model_full_path == Path(custom_multi)

    # Nettoyage des variables et rechargement par défaut
    monkeypatch.delenv("DATASET_PATH")
    monkeypatch.delenv("MODEL_BINARY_PATH")
    monkeypatch.delenv("MODEL_MULTI_PATH")
    importlib.reload(constants)
