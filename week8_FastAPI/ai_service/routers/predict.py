import time

from database import (
    get_all_models,
    get_model_by_id,
    get_prediction_logs,
    insert_prediction_log,
)
from fastapi import APIRouter, HTTPException, Query, Request
from schemas import LogItem, ModelInfo, PredictRequest, PredictResponse

router = APIRouter()


@router.post("/predict", response_model=PredictResponse)
def create(req: PredictRequest,request:Request):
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
    model = get_model_by_id(req.model_id)
    if model==None:
        raise HTTPException(status_code=404,detail="Model's id is false")
    if req.model_id == 1:
        predictor = request.app.state.bert_predictor
        start = time.perf_counter()
        pred_label, confidence = predictor.predict(req.text)
        ms = int((time.perf_counter() - start) * 1000)
    log_id=insert_prediction_log(req.model_id,req.text,pred_label,confidence,ms)

    return PredictResponse(
        log_id=log_id,
        model_name=model["model_name"],
        pred_label=pred_label,
        confidence=confidence,
        cost_ms=ms,
    )


@router.get("/models",response_model=list[ModelInfo])
def get_predict():
    list = get_all_models()
    return list

@router.get("/logs",response_model=list[LogItem])
def get_logs(model_id:int | None=None,limit:int = Query(10,ge=1,le=50)):
    return get_prediction_logs(model_id,limit)