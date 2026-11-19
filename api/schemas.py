from pydantic import BaseModel


class ImageResponse(BaseModel):
    prediction: str
    probability_malignant: float
    probability_benign: float
