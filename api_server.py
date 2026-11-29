from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from rag import RagService

app = FastAPI(title="服装电商客服 API")

_service = None


def get_rag_service()->RagService:
    global _service
    if _service is None:
        _service = RagService()
    return _service


class ChatRequest(BaseModel):
    question: str
    session_id: str


class ChatResponse(BaseModel):
    answer: str
    session_id: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="question 不能为空")
    try:
        service=get_rag_service()
        cfg={"configurable":{"session_id":req.session_id}}
        res=service.chain.invoke({"input":req.question},cfg)
        return ChatResponse(answer=res, session_id=req.session_id)
    except Exception as e:
        print(f"[chat] 失败: {type(e).__name__}: {e}")
        raise HTTPException(status_code=500, detail="服务暂时不可用") from e
