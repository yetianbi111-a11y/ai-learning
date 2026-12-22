import time

from database import get_all_models, get_model_by_id, insert_prediction_log, get_prediction_logs
from fastapi import APIRouter, HTTPException, Query
from schemas import ModelInfo, PredictRequest, PredictResponse,LogItem

router = APIRouter()


@router.post("/predict", response_model=PredictResponse)
def create(req: PredictRequest):
    """
    start = time.perf_counter()
    model_name = "BERT"
    pred_label = "work"
    confidence = 0.8
    time.sleep(0.15)
    ms = int((time.perf_counter() - start) * 1000)
    return PredictResponse(
        log_id=req.model_id,
        model_name=model_name,
        pred_label=pred_label,
        confidence=confidence,
        cost_ms=ms,
    )
    """
    start = time.perf_counter()
    model = get_model_by_id(req.model_id)
    if model==None:
        raise HTTPException(status_code=404,detail="Model's id is false")
    time.sleep(0.15)
    ms = int((time.perf_counter() - start) * 1000)
    input_summary = req.text[:200]
    log_id=insert_prediction_log(req.model_id,input_summary,"经济",0.8,ms)

    return PredictResponse(
        log_id=log_id,
        model_name=model["model_name"],
        pred_label="经济",
        confidence=0.8,
        cost_ms=ms,
    )


@router.get("/models",response_model=list[ModelInfo])
def get_predict():
    list = get_all_models()
    return list

@router.get("/logs",response_model=list[LogItem])
def get_logs(model_id:int | None=None,limit:int = Query(10,ge=1,le=50)):
    return get_prediction_logs(model_id,limit)