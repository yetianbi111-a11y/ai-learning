from fastapi import FastAPI
from routers import predict

app = FastAPI(title="AI 模型后端推理服务")

app.include_router(predict.router,prefix="/api",tags=["模型推理"])
