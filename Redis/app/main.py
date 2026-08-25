"""
Redis 학습 데모 - 실시간 메시지 스트림

이 앱 하나로 Redis의 핵심 기능 3가지를 보여줍니다.
  1) Pub/Sub  : 메시지를 실시간으로 모든 화면에 방송
  2) List     : 최근 메시지 목록 저장 (큐/히스토리)
  3) Counter  : INCR 로 전체 메시지 수 카운트
"""
import os
import json
import asyncio

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse, FileResponse
import redis.asyncio as redis

# Redis 연결 (docker-compose 안에서는 host 이름이 'redis')
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
r = redis.Redis(host=REDIS_HOST, port=6379, decode_responses=True)

app = FastAPI(title="Redis 데모")

CHANNEL = "demo:messages"   # Pub/Sub 채널 이름
LIST_KEY = "demo:recent"    # 최근 메시지 List
COUNT_KEY = "demo:count"    # 메시지 카운터


@app.get("/")
async def index():
    """메인 화면(HTML) 제공"""
    return FileResponse("index.html")


@app.post("/send")
async def send(req: Request):
    """
    메시지 전송 -> Redis 3가지 동작이 한번에 일어납니다.
    """
    body = await req.json()
    msg = {
        "user": body.get("user", "익명") or "익명",
        "text": body.get("text", ""),
    }
    payload = json.dumps(msg, ensure_ascii=False)

    # (1) 전체 카운터 +1
    await r.incr(COUNT_KEY)
    # (2) 최근 목록 맨 앞에 추가하고, 최대 50개만 유지
    await r.lpush(LIST_KEY, payload)
    await r.ltrim(LIST_KEY, 0, 49)
    # (3) 구독 중인 모든 화면으로 실시간 방송
    await r.publish(CHANNEL, payload)

    return {"ok": True}


@app.get("/stats")
async def stats():
    """현재 카운터와 최근 메시지 목록을 반환 (화면 첫 로딩용)"""
    count = await r.get(COUNT_KEY) or "0"
    recent_raw = await r.lrange(LIST_KEY, 0, 49)
    recent = [json.loads(x) for x in recent_raw]
    return {"count": int(count), "recent": recent}


@app.get("/stream")
async def stream():
    """
    Server-Sent Events(SSE).
    Redis Pub/Sub 을 구독해서, 새 메시지가 오면 즉시 브라우저로 흘려보냅니다.
    """
    async def event_generator():
        pubsub = r.pubsub()
        await pubsub.subscribe(CHANNEL)
        try:
            while True:
                message = await pubsub.get_message(
                    ignore_subscribe_messages=True, timeout=1.0
                )
                if message and message["type"] == "message":
                    yield f"data: {message['data']}\n\n"
                else:
                    # 연결 유지용 keep-alive
                    yield ": keep-alive\n\n"
                await asyncio.sleep(0.01)
        finally:
            await pubsub.unsubscribe(CHANNEL)
            await pubsub.close()

    return StreamingResponse(event_generator(), media_type="text/event-stream")
