# 5장: 레이블이 지정되지 않은 데이터에 대한 사전 학습

&nbsp;
## 메인 챕터 코드

- [01_main-chapter-code](01_main-chapter-code)에는 메인 챕터 코드가 포함되어 있습니다.

&nbsp;
## 보너스 자료

- [02_alternative_weight_loading](02_alternative_weight_loading)에는 OpenAI에서 모델을 사용할 수 없는 경우 대체 위치에 GPT 모델을 로드하는 코드가 포함되어 있습니다.
- [03_bonus_pretraining_on_gutenberg](03_bonus_pretraining_on_gutenberg)에는 Project Gutenberg의 전체 도서 모음에 LLM을 더 오랫동안 사전 학습하는 코드가 포함되어 있습니다.
- [04_learning_rate_schedulers](04_learning_rate_schedulers)에는 배율이와 그레이디언트 클리핑을 포함하는 것보다 훈련 기능을 구현하는 코드가 포함되어 있습니다.
- [05_bonus_hparam_tuning](05_bonus_hparam_tuning)에는 전설적인 가족이 포함되어 있습니다.
- [06_user_interface](06_user_interface)는 사전 훈련된 LLM과 결합 기능을 사용하여 대화형 사용자 인터페이스를 구현합니다.
- [08_memory_efficient_weight_loading](08_memory_efficient_weight_loading)에는 PyTorch의 `load_state_dict`통화를 통해 모델을 볼 수 있는 것을 로드하는 방법을 보여주는 혁신적인 노트북이 있습니다.
- [09_extending-tokenizers](09_extending-tokenizers)에는 GPT-2 BPE 토크나이저의 처음부터 구현이 포함되어 있습니다.
- [10_llm-training-speed](10_llm-training-speed)는 LLM 훈련 속도를 향상시켜 PyTorch 기능 팁을 보여줍니다.

&nbsp;
## 처음부터 LLM 하자

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/qwen/qwen-overview.webp">

&nbsp;


- [07_gpt_to_llama](07_gpt_to_llama)에는 GPT를 구현하는 Llama 3.2로 변환 기능 지원이 포함되어 Meta AI에서 사전 훈련된 사용자를 로드합니다.
- [11_qwen3](11_qwen3) 기본, 강도 및 코딩 모델 변형의 사전한 사용자를 로드하는 코드를 포함하는 Qwen3 0.6B 및 Qwen3 30B-A3B(Mixture-of-Experts)의 처음부터 구현
- [12_gemma3](12_gemma3) 사전 훈련된 컨텐츠를 로드하는 코드를 포함하여 Gemma 3 270M의 처음부터 구현 및 KV 캐시를 사용하는 액세서리
- [13_olmo3](13_olmo3) Olmo 3 7B 및 32B(Base, Instruct 및 Think 변형)의 처음부터 형태 및 KV 클래스를 사용하는 액세서리(사전 훈련된 연대를 로드하는 코드 포함)

&nbsp;
## 이 장의 코드에 따른 비디오

<br>
<br>

[![동영상 링크](https://img.youtube.com/vi/Zar2TJv-sE0/0.jpg)](https://www.youtube.com/watch?v=Zar2TJv-sE0)