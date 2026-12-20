from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI()

todos = {}
next_id = 1


class TodoItem(BaseModel):
    title: str
    done: bool = False


@app.post("/todos")
def create_todo(item: TodoItem):
    global next_id
    new_todo = {"id": next_id, "title": item.title, "done": item.done}
    todos[next_id] = new_todo
    next_id += 1
    return new_todo


@app.get("/todos")
def get_todo():
    return list(todos.values())


@app.put("/todos/{todo_id}")
def update_todo(todo_id: int, item: TodoItem):
    if todo_id not in todos:
        raise HTTPException(status_code=404, detail="找不到这条待办")
    todos[todo_id]["title"] = item.title
    todos[todo_id]["done"] = item.done
    return todos[todo_id]


@app.delete("/todos/{todo_id}")
def delete_todo(todo_id: int):
    if todo_id not in todos:
        raise HTTPException(status_code=404, detail="找不到这条待办")
    del todos[todo_id]
    return {"message": f"已删除 {todo_id} 号待办"}
