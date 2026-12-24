from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from routers import predict
from services.inference import BertPredictor

BASE_DIR = Path(__file__).resolve().parent

@asynccontextmanager
async def lifespan(app: FastAPI):
    # ===== 服务启动时执行（只跑 1 次！）=====
    ckpt_path = BASE_DIR / "weights" / "best_model.pth"
    print("正在加载 BERT 模型权重...")
    app.state.bert_predictor = BertPredictor(str(ckpt_path))
    print("BERT 模型加载完成，服务准备就绪！")
    yield
    # ===== 服务关闭时执行（清理资源）=====
    print("正在关闭服务，释放模型资源...")
    app.state.bert_predictor = None

app = FastAPI(title="AI 模型后端推理服务",lifespan=lifespan)

app.include_router(predict.router,prefix="/api",tags=["模型推理"])
