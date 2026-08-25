# Kafka 학습용 데모 🐘

Python + Docker Compose 로 만든 **가장 간단한 Kafka 실습 환경**입니다.
메시지가 흐르는 모습을 터미널과 웹 UI 두 가지로 직접 눈으로 봅니다.

## Kafka 핵심 개념 (30초 요약)

```
 [Producer] ──메시지──▶ [ Kafka 토픽(demo-topic) ] ──메시지──▶ [Consumer]
  생산자                    중간 저장소/우체통                      소비자
```

- **Producer(생산자)**: 데이터를 만들어 Kafka로 보냄
- **Topic(토픽)**: 메시지가 쌓이는 이름표가 붙은 통 (여기선 `demo-topic`)
- **Consumer(소비자)**: 토픽을 구독해서 메시지를 꺼내 씀
- **Partition(파티션)**: 토픽을 여러 조각으로 나눈 것 → 병렬 처리 가능
- 생산자와 소비자는 **서로를 몰라도 됨**. Kafka가 중간에서 버퍼 역할을 함

## 준비물

- Docker Desktop (실행 중이어야 함)
- Python 3.8+

## 실행 순서

### 1. Kafka + UI 띄우기

```bash
docker compose up -d
```

- `kafka` 컨테이너: 실제 메시지 브로커 (포트 9092)
- `kafka-ui` 컨테이너: 웹 대시보드 (포트 8080)

브라우저에서 **http://localhost:8080** 접속 → 토픽, 메시지, 소비자 그룹을 눈으로 확인.

### 2. 파이썬 라이브러리 설치

```bash
pip install -r requirements.txt
```

### 3. 터미널 2개를 띄워서 데이터 흐름 보기

**터미널 A — 소비자 먼저 실행:**
```bash
python consumer.py
```

**터미널 B — 생산자 실행:**
```bash
python producer.py
```

→ B에서 1초마다 보낸 센서 데이터가 A에 바로 출력됩니다.
→ 동시에 http://localhost:8080 의 `demo-topic` 에서도 메시지가 쌓이는 걸 볼 수 있습니다.

## 재미있는 실험 💡

1. **소비자 병렬 처리**: `consumer.py` 를 터미널 2~3개에서 동시에 실행 →
   같은 `demo-group` 안에서 파티션이 나뉘어 메시지가 분배됩니다.
2. **버퍼 확인**: 소비자를 모두 끄고 생산자만 돌린 뒤 → 나중에 소비자를 켜면
   그동안 쌓인 메시지를 `earliest` 설정 덕분에 처음부터 다시 읽습니다.
3. **UI에서 직접 보기**: Kafka UI → Topics → demo-topic → Messages 탭에서
   실제 저장된 JSON 메시지를 확인.

## 정리(종료)

```bash
docker compose down        # 컨테이너 종료
docker compose down -v     # 데이터까지 완전 삭제
```

## 파일 구성

| 파일 | 역할 |
|------|------|
| `docker-compose.yml` | Kafka 브로커 + Kafka UI 정의 |
| `producer.py` | 1초마다 센서 데이터 전송 |
| `consumer.py` | 메시지를 받아서 출력 |
| `requirements.txt` | 파이썬 의존성 (`kafka-python-ng`) |
