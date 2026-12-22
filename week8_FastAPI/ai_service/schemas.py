from datetime import datetime

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    model_id: int = Field(..., ge=1)
    text: str = Field(..., min_length=1, max_length=500)


class PredictResponse(BaseModel):
    log_id: int
    model_name:str
    pred_label:str
    confidence:float
    cost_ms:int

class ModelInfo(BaseModel):
    id:int
    model_name:str
    task_type:str
    val_acc:float | None =None


class LogItem(BaseModel):
    id: int
    model_name: str
    input_summary: str
    pred_label: str
    confidence: float
    cost_ms: int
    created_at: datetime