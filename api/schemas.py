from pydantic import BaseModel, Field
from typing import Dict


class BinaryclassResponse(BaseModel):
    prediction: str
    probability_malignant: float
    probability_benign: float
    medical_decision: str
    decision_threshold: float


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
    medical_decision: str = Field(
        ..., description="Décision médicale basée sur le seuil de confiance"
    )
    decision_threshold: float = Field(
        ..., ge=0.0, le=1.0, description="Seuil de confiance pour la décision médicale"
    )
