# LLMs-from-scratch 학습 가이드 (1~7장 기준)

## 0) 전체 진입점
- 코드는 루트에 둔 저장소에서 시작: `LLMs-from-scratch`
- 현재 목표: 1장에서 7장까지 이론/실전 병행, 매 챕터마다 **예제 실행 + 구현 디버깅**까지.
- 네가 가진 배경(PLC/SCADA/자동화) 기준으로 “센서 파이프라인” 비유로 같이 정리.

## 1) 권장 학습 순서
1. [ch01](LLMs-from-scratch/ch01/README.ko.md): 전체 파이프라인 개념 정리
2. [ch02](LLMs-from-scratch/ch02/README.md): 텍스트 데이터셋 준비와 토크나이징
3. [ch03](LLMs-from-scratch/ch03/README.md): 어텐션 기본 동작 이해
4. [ch04](LLMs-from-scratch/ch04/README.md): GPT 구조 구현, 블록 구성, KV 캐시/최적화
5. [ch05](LLMs-from-scratch/ch05/README.md): 프리트레인(학습 루프, 학습 속도)
6. [ch06](LLMs-from-scratch/ch06/README.md): 파인튜닝(분류·데이터셋)
7. [ch07](LLMs-from-scratch/ch07/README.md): 지시 따라 학습(DPO/Preference), 평가
8. 부록(A~E): PyTorch 보강, 확장 최적화, 토크나이저 비교, MoE/LoRA 등

## 2) 한 번에 안 끝내는 이유
- 한 챕터는 코드량이 크고, 같은 개념이 뒤에서 반복 사용됨.
- “1회독”은 구조 이해용, “2회독”은 주석 달고 직접 재작성용, “3회독”은 하이퍼파라미터 튜닝용으로 가라.

## 3) 반드시 지킬 3단계 루틴
- 1단계(문서 이해): 해당 챕터 README를 처음부터 끝까지 읽되 코드는 손대지 않기.
- 2단계(재작성 실행): `chXX/01_main-chapter-code` 스크립트를 직접 타이핑 후 실행.
- 3단계(변형 실험): 주석/설명 주석 추가 위치를 바꿔보며 [Batch, Seq_len, Dim] 로그 추적.

## 4) 매일 학습 체크리스트
- 오늘 다룰 개념을 한 문장으로 정의했는가?
- 한 줄이라도 코드와 산업 공정 개념을 대응해 설명했는가?
- 디버깅 실패 포인트를 원인/대응/재현조건까지 기록했는가?
- 다음 섹션에서 다시 써먹을 “실수 방지 템플릿”을 3개 이상 적었는가?

## 5) 주의 질문(강의형 압박 문제)
1. 이 코드에서 `LayerNorm`을 없애면 학습 중 무엇이 흔들리는가?
2. `Causal Mask` 없이 추론하면 왜 데이터 누설이 생기고, 검증 지표가 왜 과장되는가?

## 6) 번역 상태
- 저장소 내 주요 `.md`, `.py` 파일에서 주석/문서 한글화 작업을 진행했음.
- 작업 스크립트: [translate_en_to_ko_batch.py](translate_en_to_ko_batch.py)
- 기본 파일 예시:
  - [ch01/README.ko.md](LLMs-from-scratch/ch01/README.ko.md)
  - [ch01/reading-recommendations.ko.md](LLMs-from-scratch/ch01/reading-recommendations.ko.md)

## 7) 남은 작업 처리 방식
- 대용량 폴더(예: `ch05/10_llm-training-speed`, `ch05/11_qwen3`)는 폴더 단위 번역으로 1회 더 반복.
- 번역되지 않은 영어 텍스트가 남으면 바로 다음 요청에서 폴더 지정해서 이어서 처리 가능.
