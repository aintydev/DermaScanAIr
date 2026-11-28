from pydantic import BaseModel, Field
from typing import Dict


class BinaryclassResponse(BaseModel):
    prediction: str
    probability_malignant: float
    probability_benign: float


class MulticlasseResponse(BaseModel):
    predicted_class: str = Field(..., description="Classe prédite (argmax)")
    predicted_class_index: int = Field(
        ..., ge=0, description="Indice de la classe prédite"
    )
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Probabilité associée à la classe prédite"
    )
    probabilities: Dict[str, float] = Field(
        ..., description="Probabilité pour chaque classe"
    )
    predicted_class_adj: str = Field(..., description="Classe ajustéé (argmax)")
    predicted_class_adj_index: int = Field(
        ..., ge=0, description="Indice de la classe ajustée"
    )
    confidence_adj: float = Field(
        ..., ge=0.0, le=1.0, description="Probabilité associée à la classe ajustée"
    )
    probabilities_adj: Dict[str, float] = Field(
        ..., description="Probabilité pour chaque classe ajustée"
    )
