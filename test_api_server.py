from fastapi.testclient import TestClient
from api_server import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_chat_ok():
    r = client.post("/chat", json={"question": "羽绒服充绒量怎么选？", "session_id": "u001"})
    assert r.status_code == 200
    body = r.json()
    assert body["session_id"] == "u001"
    assert len(body["answer"]) > 10
    assert "来源" in body["answer"]          # 你的 prompt 要求标来源，接口要透传


def test_chat_empty_question():
    r = client.post("/chat", json={"question": "", "session_id": "u001"})
    assert r.status_code in (400, 422)        # 空问题不能进检索


def test_chat_missing_field():
    r = client.post("/chat", json={"session_id": "u001"})   # 故意不给 question
    assert r.status_code == 422
    assert "question" in str(r.json()["detail"])            # 顺手验证报错指向正确字段
               # pydantic 自动拦，你不用写代码


def test_chat_session_isolation():
    a = client.post("/chat", json={"question": "真丝怎么保养", "session_id": "A"}).json()
    b = client.post("/chat", json={"question": "真丝怎么保养", "session_id": "B"}).json()
    assert a["session_id"] != b["session_id"]


def run(name, fn):
    print(f"  {name} ...", end=" ", flush=True)
    fn()
    print("OK")


if __name__ == "__main__":
    run("health", test_health)
    run("chat_ok", test_chat_ok)
    run("empty_question", test_chat_empty_question)
    run("missing_field", test_chat_missing_field)
    run("session_isolation", test_chat_session_isolation)
    print("\n5/5 全部通过")

