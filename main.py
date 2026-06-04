import json
import os
import random
from pathlib import Path
from typing import Any

import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

app = FastAPI(
    title="AI面试题库",
    description="基于 InterviewGuide + devops-exercises 的面试题库，支持 DeepSeek AI 模拟面试评估",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "qa_data.json"
INDEX_FILE = BASE_DIR / "index.html"
DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions"
DEFAULT_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
MAX_PRACTICE_SIZE = 50
MAX_INTERVIEW_QUESTIONS = 12

ROLE_CONFIGS = {
    "backend": {
        "label": "后端工程师",
        "categories": ["C++", "操作系统", "计算机网络", "数据结构与算法", "Linux", "Git"],
    },
    "devops": {
        "label": "DevOps工程师",
        "categories": ["Linux", "Docker", "Kubernetes", "CI/CD", "Terraform", "DevOps", "自动化工具", "安全", "SRE", "Git"],
    },
    "cpp": {
        "label": "C++开发",
        "categories": ["C++", "STL", "内存管理", "数据结构与算法", "算法"],
    },
    "qa": {
        "label": "测试工程师",
        "categories": ["面试题/HR题", "Linux", "Shell编程", "算法", "Git", "CI/CD", "软件测试"],
    },
    "general": {
        "label": "通用面试",
        "categories": ["算法", "数据结构与算法", "计算机网络", "操作系统", "Linux", "面试题/HR题"],
    },
}

QUESTION_BANK: dict[str, Any] | None = None
QUESTIONS_BY_ID: dict[str, dict[str, Any]] = {}


class PracticeRequest(BaseModel):
    role: str = Field(default="general")
    category: str | None = None
    difficulty: str | None = None
    count: int = Field(default=10, ge=1, le=MAX_PRACTICE_SIZE)
    keyword: str | None = None


class InterviewStartRequest(BaseModel):
    role: str = Field(default="general")
    question_count: int = Field(default=5, ge=3, le=MAX_INTERVIEW_QUESTIONS)
    difficulty: str | None = None
    focus_categories: list[str] = Field(default_factory=list)


class InterviewAnswer(BaseModel):
    question_id: str
    answer: str = Field(min_length=1)


class InterviewFinishRequest(BaseModel):
    role: str = Field(default="general")
    transcript: list[InterviewAnswer]


def load_question_bank() -> dict[str, Any]:
    global QUESTION_BANK, QUESTIONS_BY_ID
    if QUESTION_BANK is None:
        with DATA_FILE.open("r", encoding="utf-8") as handle:
            QUESTION_BANK = json.load(handle)
        QUESTIONS_BY_ID = {
            question["id"]: question for question in QUESTION_BANK.get("questions", [])
        }
    return QUESTION_BANK


def matches_keyword(question: dict[str, Any], keyword: str) -> bool:
    text = " ".join(
        [
            question.get("title", ""),
            question.get("answer", ""),
            question.get("category", ""),
            question.get("section", ""),
            " ".join(question.get("tags", [])),
        ]
    ).lower()
    return keyword.lower() in text


def normalize_role(role: str) -> str:
    return role if role in ROLE_CONFIGS else "general"


def filter_questions(
    role: str,
    category: str | None = None,
    difficulty: str | None = None,
    keyword: str | None = None,
    focus_categories: list[str] | None = None,
) -> list[dict[str, Any]]:
    bank = load_question_bank()
    questions = bank.get("questions", [])
    role_key = normalize_role(role)
    allowed_categories = set(ROLE_CONFIGS[role_key]["categories"])
    if focus_categories:
        allowed_categories &= set(focus_categories)

    filtered: list[dict[str, Any]] = []
    for question in questions:
        if category and question.get("category") != category:
            continue
        if question.get("category") not in allowed_categories and role_key != "general":
            continue
        if difficulty and question.get("difficulty") != difficulty:
            continue
        if keyword and not matches_keyword(question, keyword):
            continue
        filtered.append(question)

    if not filtered and role_key != "general":
        return filter_questions(
            "general",
            category=category,
            difficulty=difficulty,
            keyword=keyword,
            focus_categories=focus_categories,
        )
    return filtered


def summarize_question(question: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": question.get("id"),
        "title": question.get("title"),
        "category": question.get("category"),
        "section": question.get("section"),
        "difficulty": question.get("difficulty"),
        "tags": question.get("tags", []),
        "answer": question.get("answer"),
    }


def pick_questions(candidates: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    if len(candidates) <= count:
        return [summarize_question(item) for item in candidates]
    return [summarize_question(item) for item in random.sample(candidates, count)]


def build_headers() -> dict[str, str]:
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="未配置 DEEPSEEK_API_KEY 环境变量")
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }


def call_deepseek(system_prompt: str, user_prompt: str) -> dict[str, Any]:
    payload = {
        "model": DEFAULT_MODEL,
        "temperature": 0.3,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    response = requests.post(
        DEEPSEEK_API_URL,
        headers=build_headers(),
        json=payload,
        timeout=60,
    )
    response.raise_for_status()
    result = response.json()
    content = result["choices"][0]["message"]["content"]
    return json.loads(content)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(INDEX_FILE, media_type="text/html")


@app.get("/api/questions")
async def get_questions() -> Any:
    try:
        return load_question_bank()
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)


@app.get("/api/stats")
async def get_stats() -> Any:
    try:
        data = load_question_bank()
        return {
            "meta": data.get("meta"),
            "categories": data.get("categories"),
            "roles": [
                {"key": key, "label": value["label"], "categories": value["categories"]}
                for key, value in ROLE_CONFIGS.items()
            ],
            "difficulties": ["高频", "中等", "低频"],
        }
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)


@app.get("/api/roles")
async def get_roles() -> list[dict[str, Any]]:
    return [
        {"key": key, "label": value["label"], "categories": value["categories"]}
        for key, value in ROLE_CONFIGS.items()
    ]


@app.post("/api/practice")
async def practice_questions(request: PracticeRequest) -> dict[str, Any]:
    candidates = filter_questions(
        role=request.role,
        category=request.category,
        difficulty=request.difficulty,
        keyword=request.keyword,
    )
    questions = pick_questions(candidates, request.count)
    return {
        "role": normalize_role(request.role),
        "count": len(questions),
        "total_candidates": len(candidates),
        "questions": questions,
    }


@app.post("/api/interview/start")
async def interview_start(request: InterviewStartRequest) -> dict[str, Any]:
    candidates = filter_questions(
        role=request.role,
        difficulty=request.difficulty,
        focus_categories=request.focus_categories,
    )
    questions = pick_questions(candidates, request.question_count)
    return {
        "role": normalize_role(request.role),
        "role_label": ROLE_CONFIGS[normalize_role(request.role)]["label"],
        "question_count": len(questions),
        "questions": questions,
        "instructions": [
            "请认真思考每道题后再作答，不要查看参考答案。",
            "你的回答将被发送给 DeepSeek AI 进行评分。",
            "尽量使用专业术语和具体例子来回答。",
        ],
    }


@app.post("/api/interview/finish")
async def interview_finish(request: InterviewFinishRequest) -> dict[str, Any]:
    if not request.transcript:
        raise HTTPException(status_code=400, detail="答题记录为空")

    transcript_payload = []
    for item in request.transcript:
        question = QUESTIONS_BY_ID.get(item.question_id)
        if not question:
            continue
        transcript_payload.append(
            {
                "question": question.get("title"),
                "reference_answer": question.get("answer"),
                "candidate_answer": item.answer,
                "category": question.get("category"),
                "difficulty": question.get("difficulty"),
            }
        )

    if not transcript_payload:
        raise HTTPException(status_code=400, detail="没有有效的答题记录")

    system_prompt = (
        "你是一位资深技术面试官，请根据以下面试记录进行评估。"
        "请严格按照以下格式返回合法 JSON："
        "JSON 包含 overall_score(0-100 整数), hiring_recommendation, strengths(数组), weaknesses(数组), "
        "summary, per_question(数组)。"
        "per_question 中每项包含 question, score, feedback, follow_up。"
    )
    user_prompt = json.dumps(
        {
            "role": normalize_role(request.role),
            "role_label": ROLE_CONFIGS[normalize_role(request.role)]["label"],
            "transcript": transcript_payload,
        },
        ensure_ascii=False,
    )

    try:
        evaluation = call_deepseek(system_prompt, user_prompt)
    except requests.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"DeepSeek API 请求失败: {exc.response.text}",
        ) from exc
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=502,
            detail=f"DeepSeek 网络连接失败: {exc}",
        ) from exc
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"DeepSeek 返回了无效 JSON: {exc}",
        ) from exc

    return {
        "role": normalize_role(request.role),
        "role_label": ROLE_CONFIGS[normalize_role(request.role)]["label"],
        "result": evaluation,
    }


@app.get("/qa_data.json")
async def qa_data_file() -> FileResponse:
    return FileResponse(DATA_FILE, media_type="application/json")
