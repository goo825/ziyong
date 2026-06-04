from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
import os, json

app = FastAPI(
    title="AI 面试题库",
    description="基于 InterviewGuide + devops-exercises 的 2079 道面试题",
)

DATA_FILE = os.path.join(os.path.dirname(__file__), "qa_data.json")


@app.get("/api/questions")
async def get_questions():
    """返回全部面试题数据"""
    try:
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/api/stats")
async def get_stats():
    """仅返回元数据（分类统计），比全量数据轻量很多"""
    try:
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {"meta": data.get("meta"), "categories": data.get("categories")}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/qa_data.json")
async def qa_data_file():
    """直接暴露原始 JSON 文件，作为前端 fetch 的备用路径"""
    return FileResponse(DATA_FILE, media_type="application/json")


@app.get("/")
async def index():
    return FileResponse(
        os.path.join(os.path.dirname(__file__), "index.html"),
        media_type="text/html",
    )
