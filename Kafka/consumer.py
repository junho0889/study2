"""
소비자(Consumer): Kafka 토픽에서 메시지를 읽어오는 프로그램.

실행: python consumer.py
'demo-topic' 을 구독하며 새 메시지가 오면 바로 화면에 출력합니다.

팁) 터미널 여러 개에서 동시에 실행하면, 같은 group_id 안에서
    파티션이 나뉘어 메시지가 분배되는 모습(병렬 처리)을 볼 수 있습니다.
"""
import json

from kafka import KafkaConsumer

TOPIC = "demo-topic"

consumer = KafkaConsumer(
    TOPIC,
    bootstrap_servers="localhost:9092",
    group_id="demo-group",          # 같은 그룹끼리 메시지를 나눠 가짐
    auto_offset_reset="earliest",   # 처음부터 읽기 (이미 쌓인 메시지도 봄)
    value_deserializer=lambda v: json.loads(v.decode("utf-8")),
    key_deserializer=lambda k: k.decode("utf-8") if k else None,
)

print(f"[Consumer] '{TOPIC}' 토픽 구독 시작 (Ctrl+C 로 종료)\n")

try:
    for record in consumer:
        print(
            f"[받음] partition={record.partition} offset={record.offset} "
            f"key={record.key} value={record.value}"
        )
except KeyboardInterrupt:
    print("\n[Consumer] 종료합니다.")
finally:
    consumer.close()
