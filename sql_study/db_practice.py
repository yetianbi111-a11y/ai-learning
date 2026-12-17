import pymysql
from datetime import datetime
# 1. 连接你本地刚建好的 ai_learning 数据库
conn = pymysql.connect(
    host="127.0.0.1",
    port=3306,
    user="root",             # 填你本地 MySQL 的用户名
    password="123456",   # 填你本地 MySQL 的密码
    database="ai_learning",
    charset="utf8mb4",
    cursorclass=pymysql.cursors.DictCursor  # 让查询结果直接返回 Python 字典，超好用！
)

now_time = datetime.now()
try:
    with conn.cursor() as cursor:
        # ---------------- 任务 A：用 Python 插入一条新推理日志 ----------------
        insert_sql = """
            INSERT INTO prediction_logs (model_id, input_summary, pred_label, confidence, cost_ms)
            VALUES (%s, %s, %s, %s, %s)
        """
        # TODO 1: 调用 cursor.execute(insert_sql, (...)) 传入5个参数元组，比如给 3号遥感模型 插第一条日志！时间会自己加入
        cursor.execute(insert_sql,(3,'SegFormer-Crop','玉米',0.935,35))

    # 【关键！】执行完增/删/改，必须 commit 提交事务，否则数据库不会真正保存！
    conn.commit()
    print("插入成功！")

    with conn.cursor() as cursor:
        # ---------------- 任务 B：用 Python 联表查询最新日志 ----------------
        # TODO 2: 把你刚才第 3 关写的 LEFT JOIN 查询语句放进来，按 p.id DESC（最新在前）排
        query_sql = """
            select m.model_name,p.pred_label,p.confidence
            from models m 
            left join prediction_logs p on m.id = p.model_id 
        """
        cursor.execute(query_sql)
        rows = cursor.fetchall()

        print("\n当前数据库中的推理记录：")
        for row in rows:
            print(row)  # 因为配了 DictCursor，每一行直接就是 {'model_name': ..., 'pred_label': ...}

finally:
    conn.close()