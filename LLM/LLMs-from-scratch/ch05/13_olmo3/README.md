# 올모3 7B 및 32B 처음부터

이 폴더에 있는 이 [standalone-olmo3.ipynb](standalone-olmo3.ipynb) Jupyter 노트북에는 Olmo 3 7B 및 32B의 처음부터 구현하기 위해 실행하려면 약 13GB의 RAM이 필요합니다.

대체 [standalone-olmo3-plus-kvcache.ipynb](standalone-olmo3-plus-kv-cache.ipynb) 노트북은 더 나은 성능을 위해 KV 캐시를 추가합니다(단, 코드가 더 추가됨). KV 캐싱에 대해 자세히 알아보려면 [처음부터 LLM의 KV 캐시 이해 및 코딩](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms) 기사를 참조하세요.

아래는 참조 모델인 Qwen3과의 비교 비교입니다. Qwen3 0.6B 공유형 노트북에 관심이 있습니다. [여기](../11_qwen3)에서 만나보실 수 있습니다.

<br>

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/olmo3/olmo3-7B.webp?1">

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/olmo3/olmo3-32B.webp?1">

Olmo 3은 용도에 맞지 않는 다양한 버전으로 제공됩니다(아키텍처는 동일하고 파이프라인만 제외).

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/olmo3/olmo3-pipeline.webp?1">


&nbsp;
## Olmo 3는 Qwen3과 어떻게 인터페이스를 제공할까요?

세부 사항이 아닌 부분에 초점을 맞추는 이 섹션에서는 Qwen3과의 간단한 설명을 제공합니다.


7B 모델:

1. 위 그림에서 볼 수 있는 것은 Olmo 3은 Qwen3과 동일합니다. 그러나 원래 Qwen3이 아닌 Olmo 2 이전 버전에서 부품을 찾을 수 있는 것이 반대되는 것이 더 가치가 있습니다.

2) Olmo 2와 일치하게 Olmo 3은 Olmo 2 논문에서 훈련을 받는 것을 발견하기 때문에 상태 사전 표준 대신에 표준적인 규모를 사용합니다.

3) 범위도 7B 모델은 Olmo 2를 유지하고 함께 멀티 헤드를 주의하여 사용합니다.
그러나 실제로는 KV 캐시 크기를 내부적으로 조정하는 것이 좋습니다.(예: Gemma 3과 동일) 어텐션을 사용합니다.

다음으로 32B 모델:

4) 그냥 쯔지만 크기만 할 것 같아요. 또한(예: 피드포워드 레이어의 입력에서 기본 크기로 이동하는 등)은 Qwen3의 크기와 크기가 일치합니다.

5) 내 특이한 것은 일이 적기 때문에 처음에는 Qwen3보다 조금 작았으며, 보관하기 위해 32B 모델을 기념하기 위해 Qwen3의 5x에서 Olmo 3의 5.4로 작은 크기로 축소되었습니다.

6) 또한 32B 모델(드디어!)은 그룹화 쿼리를 주의를 사용한다는 점에 유의하세요.





<br>

당신은 당신에 대해 알고 있습니다. 빅고 전투고하시려면 [LLM 조작하기: DeepSeek-V3에서 Kimi K2까지: 현대 LLM 디자인 살펴보기](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison) 항목을 참조하세요.





