# 젬마3 270M 처음부터

이 폴더에 있는 이 [standalone-gemma3.ipynb](standalone-gemma3.ipynb) Jupyter 노트북에는 Gemma 3 270M의 스크래치 구현이 포함되어 있습니다. 실행하려면 약 2GB의 RAM이 필요합니다.

대체 [standalone-gemma3-plus-kvcache.ipynb](standalone-gemma3-plus-kvcache.ipynb) 서버는 더 나은 성능을 위해 KV 캐시를 추가합니다(단, 코드가 더 추가되었습니다). KV 캐싱에 대해 자세히 알아보려면 [처음부터 LLM의 KV 캐시 이해 및 코딩](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms) 기사를 참조하세요.

| 모델 | 모드 | 하드웨어 | 대신/초 | GPU 메모리(VRAM) |
| ----------------- | ----------------- | --------------- | ---------- | ----------------- |
| Gemma3모델 2억 7천만 | 교육 | 맥 미니 M4 CPU | 8 | - |
| Gemma3모델 2억 7천만 | 교육편성 | 맥 미니 M4 CPU | 9 | - |
| Gemma3모델 2억 7천만 | KV멕시 | 맥 미니 M4 CPU | 130 | - |
| Gemma3모델 2억 7천만 | KV젤리됨 | 맥 미니 M4 CPU | 224 | - |
|                   |                   |                 |            |                   |
| Gemma3모델 2억 7천만 | 교육 | 맥 미니 M4 GPU | 16 | - |
| Gemma3모델 2억 7천만 | 교육편성 | 맥 미니 M4 GPU | 오류 | - |
| Gemma3모델 2억 7천만 | KV멕시 | 맥 미니 M4 GPU | 23 | - |
| Gemma3모델 2억 7천만 | KV젤리됨 | 맥 미니 M4 GPU | 오류 | - |
|                   |                   |                 |            |                   |
| Gemma3모델 2억 7천만 | 교육 | 엔비디아 A100 GPU | 28 | 1.84GB |
| Gemma3모델 2억 7천만 | 교육편성 | 엔비디아 A100 GPU | 128 | 2.12GB |
| Gemma3모델 2억 7천만 | KV멕시 | 엔비디아 A100 GPU | 26 | 1.77GB |
| Gemma3모델 2억 7천만 | KV젤리됨 | 엔비디아 A100 GPU | 99 | 2.12GB |


아래는 참조 모델인 Qwen3 0.6B 교체와 비교한 것입니다. Qwen3 0.6B 공유형 노트북에 관심이 있습니다. [여기](../11_qwen3)에서 만나보실 수 있습니다.

<br>

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/gemma3/gemma3-vs-qwen3.webp">

<br>

당신은 당신에 대해 알고 있습니다. 빅고 전투고하시려면 [LLM 조작하기: DeepSeek-V3에서 Kimi K2까지: 현대 LLM 디자인 살펴보기](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison) 항목을 참조하세요.





