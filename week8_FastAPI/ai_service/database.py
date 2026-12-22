import os

import pymysql
from dotenv import load_dotenv

load_dotenv()


def get_connection():    #os.getenv()读出来永远是字符串
    return pymysql.connect(
        host=os.getenv("MYSQL_HOST", "127.0.0.1"),
        port=int(os.getenv("MYSQL_PORT", 3306)),
        user=os.getenv("MYSQL_USER", "root"),
        password=os.getenv("MYSQL_PASSWORD", ""),
        database=os.getenv("MYSQL_DB", "ai_learning"),
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor, # 让查询结果直接返回 Python 字典，超好用！
    )

def get_all_models():
    conn=get_connection()
    try:
        with conn.cursor() as cursor:
            query_sql="""
                select id,model_name,task_type,val_acc
                from models
            """
            cursor.execute(query_sql)
            return cursor.fetchall()
    finally:
        conn.close()

def get_model_by_id(model_id:int):
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            get_model_by_id_sql = """
            select id,model_name,task_type,val_acc
            from models
            where id = %s
            """
            cursor.execute(get_model_by_id_sql,model_id)
            return cursor.fetchone()
    finally:
        conn.close()

def insert_prediction_log(model_id,input_summary,pred_label,confidence,cost_ms):
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            insert_sql = """
            insert into prediction_logs(model_id, input_summary, pred_label, confidence, cost_ms)
            values(%s, %s, %s, %s, %s)
        """
            cursor.execute(insert_sql,(model_id, input_summary, pred_label, confidence, cost_ms))

        conn.commit()
        print("插入成功！")
        return cursor.lastrowid  #返回新插入记录的自增主键

    finally:
        conn.close()

def get_prediction_logs(model_id: int | None = None, limit: int = 10):
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            if model_id is not None:
                sql = """
                    SELECT p.id, m.model_name, p.input_summary, p.pred_label, p.confidence, p.cost_ms, p.created_at
                    FROM prediction_logs p
                    LEFT JOIN models m ON p.model_id = m.id
                    WHERE p.model_id = %s
                    ORDER BY p.id DESC
                    LIMIT %s
                """
                params = (model_id, limit)
            else:
                sql = """
                    SELECT p.id, m.model_name, p.input_summary, p.pred_label, p.confidence, p.cost_ms, p.created_at
                    FROM prediction_logs p
                    LEFT JOIN models m ON p.model_id = m.id
                    ORDER BY p.id DESC
                    LIMIT %s
                """
                params = (limit,)
            cursor.execute(sql, params)
            return cursor.fetchall()
    finally:
        conn.close()

if __name__ == "__main__": 
    print(get_all_models())

    
