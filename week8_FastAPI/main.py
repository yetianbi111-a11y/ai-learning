from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()


@app.get("/hello")  # 定义http://127.0.0.1:8000/hello这条路径
def say_hello():
    return {"message": "你好，这是我的第一个后端接口！"}


# 路径参数
@app.get("/users/{user_id}")
def get_user(user_id: int):
    return {"user_id": user_id, "info": f"这是{user_id}号用户资料"}


# 查询参数
@app.get("/items")
def get_items(page: int = 1, limit: int = 10, keyword: str | None = None):
    return {"当前页码": page, "每页条数": limit, "搜索关键词": keyword}


class Item(BaseModel):
    name: str
    price: float
    in_stock: bool = True


@app.post("/items")
def create_item(item: Item):
    return {
        "states": "succeefully create",
        "商品名称": item.name,
        "折后价": item.price * 0.8,
        "是否有货": item.in_stock,
    }
