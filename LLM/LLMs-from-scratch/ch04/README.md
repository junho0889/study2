# 4장: GPT 모델을 처음부터 구현하여 생성

&nbsp;
## 메인 챕터 코드

- [01_main-chapter-code](01_main-chapter-code)에는 메인 챕터 코드가 포함되어 있습니다.

&nbsp;
## 보너스 자료

- [02_performance-analytic](02_performance-analytic)에는 메인 장에 구현된 GPT 모델의 기능을 포함하는 분석 기능이 있습니다.
- [03_kv-cache](03_kv-cache)는 포함된 텍스트 생성 속도를 위해 KV 캐시를 구현합니다.
- [07_moe](07_moe) 전문 편집(MoE) 설명 및 형태
- [ch05/07_gpt_to_llama](../ch05/07_gpt_to_llama) GPT 복제를 Llama 3.2로 변환하기 위해 포함되어 있기 때문에 Meta AI에서 사용할 수 있는 연습을 로드합니다(4장을 한 후를 살펴보려면 흥미로운 로울 수 있는 5장을 처리하면 바로 할 수도 있습니다).


&nbsp;
## 주의 대안

&nbsp;

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/attention-alternatives/attention-alternatives.webp">

&nbsp;

- [04_gqa](04_gqa)에는 대부분의 최신 LLM(Llama 4, gpt-oss, Qwen3, Gemma 3 등)에서 일반 Multi-Head Attention(MHA) 대신 사용되는 GQA(Grouped-Query Attention)에 대한 소개가 포함되어 있습니다.
- [05_mla](05_mla)에는 일반 Multi-Head Attention(MHA)의 대안으로 DeepSeek V3에서 사용되는 Multi-Head Latent Attention(MLA)에 대한 소개가 포함되어 있습니다.
- [06_swa](06_swa)에는 Gemma 3 및 기타 제품에서 사용되는 SWA(Sliding Window Attention)에 대한 소개가 포함되어 있습니다.
- [08_deltanet](08_deltanet) 인기 있는 다양한 어텐션 변형인 Gated DeltaNet에 대한 설명(Qwen3-Next 및 Kimi Linear에서 사용됨)


&nbsp;
## 더

아래 비디오에서는 보충 자료로 일부 장의 내용을 다루는 코드 따라 세션을 제공합니다.

<br>
<br>

[![동영상 링크](https://img.youtube.com/vi/YSAkgEarBGE/0.jpg)](https://www.youtube.com/watch?v=YSAkgEarBGE)
