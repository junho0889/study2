# ⚡ Redis 학습 데모 (실시간 메시지 스트림)

Python + Docker Compose 로 Redis의 핵심 기능을 **눈으로 보면서** 배우는 데모입니다.

## 구성 (컨테이너 3개)

| 서비스 | 역할 | 접속 주소 |
|---|---|---|
| `redis` | 데이터 저장소 (Redis 본체) | localhost:6379 |
| `web` | Python(FastAPI) 웹앱 — 데이터 흐름 화면 | http://localhost:8000 |
| `redisinsight` | Redis를 눈으로 보는 공식 UI | http://localhost:5540 |

## 실행 방법

```bash
docker compose up --build
```

- 데모 화면:  http://localhost:8000
- Redis UI :  http://localhost:5540

종료: `Ctrl+C` 후 `docker compose down` (데이터까지 삭제하려면 `docker compose down -v`)

## 데모 사용법

1. http://localhost:8000 접속 후 메시지 전송
2. **탭을 하나 더 열어두면** 한쪽에서 보낸 메시지가 다른 쪽에 실시간 등장 → Pub/Sub 방송 체감
3. http://localhost:5540 (RedisInsight)에서 Redis 연결 후 `demo:*` 키 확인
   - 연결 정보: Host `redis`, Port `6379` (또는 Host `host.docker.internal`)

## 이 데모가 보여주는 Redis 핵심 기능

| 기능 | 명령어 | 이 데모에서의 역할 |
|---|---|---|
| **Counter** | `INCR demo:count` | 전체 메시지 수 카운트 |
| **List** | `LPUSH` / `LTRIM` / `LRANGE` | 최근 메시지 50개 보관 (히스토리/큐) |
| **Pub/Sub** | `PUBLISH` / `SUBSCRIBE` | 새 메시지를 모든 화면에 실시간 방송 |

## 데이터 흐름

```
[브라우저] --POST /send--> [Python 웹앱] --+--> INCR  demo:count   (카운터)
                                            +--> LPUSH demo:recent  (목록)
                                            +--> PUBLISH demo:messages
                                                        |
                                                        v  (Redis Pub/Sub)
[모든 브라우저] <--SSE /stream-- [Python 웹앱] <--SUBSCRIBE--+
```
