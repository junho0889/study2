"""
생산자(Producer): Kafka 토픽으로 메시지를 계속 보내는 프로그램.

실행: python producer.py
1초마다 가짜 센서 데이터를 만들어 'demo-topic' 으로 전송합니다.
"""
import json
import time
import random
from datetime import datetime

from kafka import KafkaProducer

TOPIC = "demo-topic"

# localhost:9092 = docker-compose 가 호스트로 열어준 Kafka 포트
producer = KafkaProducer(
    bootstrap_servers="localhost:9092",
    # 파이썬 dict -> JSON 문자열 -> bytes 로 자동 변환해서 전송
    value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    key_serializer=lambda k: k.encode("utf-8") if k else None,
)

print(f"[Producer] '{TOPIC}' 토픽으로 메시지 전송 시작 (Ctrl+C 로 종료)\n")

sensors = ["sensor-A", "sensor-B", "sensor-C"]
count = 0

try:
    while True:
        count += 1
        sensor = random.choice(sensors)
        message = {
            "id": count,
            "sensor": sensor,
            "temperature": round(random.uniform(20.0, 30.0), 2),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }

        # key 를 sensor 로 주면 같은 센서는 같은 파티션으로 모임
        producer.send(TOPIC, key=sensor, value=message)
        producer.flush()  # 즉시 전송 보장

        print(f"[보냄] {message}")
        time.sleep(1)
except KeyboardInterrupt:
    print("\n[Producer] 종료합니다.")
finally:
    producer.close()
