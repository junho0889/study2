#그룹화 쿼리 어텐션(GQA)

이 자료는 일반 Multi-Head Attention(MHA)보다 Grouped-Query Attention(GQA)을 사용할 때 메모리 절약을 보여줍니다.

&nbsp;
## 소개

GQA(Grouped-Query Attention)는 앞으로 몇 년 동안 MHA(Multi-Head Attention)보다 컴퓨팅 및 보안을 대체하는 새로운 표준이 더 좋아합니다. 새로운 것이 2023년 [GQA: 다중 헤드 출력 포인트에서 일반화 콘솔 변환기 모델 교육](https://arxiv.org/abs/2305.13245)으로 시작됩니다. 그리고 오래된 Llama 2 시리즈의 더 큰 변형이 가능합니다.

다음은 간편 GQA 요약입니다. 각 헤드에 고유한 키와 값이 설정되어 있는 MHA와 자동차 GQA는 메모리 모듈을 내부적으로 여러 헤드를 그룹화하여 일치 키와 값을 예측을 공유합니다.

예를 들어 아래 그림에 자세히 설명된 것처럼 3개의 키-값 그룹과 6개의 어텐션 헤드가 있는 경우 헤드 1과 2는 하나의 키와 값 세트를 공유하고 헤드 3과 4, 헤드 5와 6은 각각 다른 키와 값 세트를 공유합니다.

&nbsp;

![GQA](https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/gqa-memory/1.webp?1)

&nbsp;

키와 값을 공유하면 키와 값의 총 계산 횟수가 줄어들어 메모리 사용량이 줄어들고 효율성이 향상됩니다.

요약 부분, GQA의 핵심 아이디어는 키와 가치 헤드를 여러 개의 쿼리 헤드에서 공유하여 그 수를 줄이는 것입니다. (1) 모델의 추가 가능 축소고 (2) KV 캐시에서 저장하고 검색해야 하는 키와 값이 더 적기 때문에 키와 값이 텐서의 메모리 끝을 줄입니다.

GQA는 주로 MHA에 대한 처리 처리 방법에 관한 연구(예: [원본 GQA 논문](https://arxiv.org/abs/2305.13245) 및 [Llama 2](https://arxiv.org/abs/2307.09288))에 LLM 화면에 MHA와 같은 처리 프로세스가 있습니다.

그러나 이는 키-값 그룹의 수가 신중하게 선택되었다고 가정합니다. 모든 어텐션 헤드가 단일 키-값 그룹(다중 쿼리 어텐션이라고 함)을 공유하는 극단적인 경우에는 메모리 사용량이 훨씬 더 급격하게 감소하지만 모델링 성능이 저하될 수 있습니다. (그리고 반대로, 키-값 그룹 수를 쿼리 헤드 수와 동일하게 설정하면 표준 다중 헤드 어텐션으로 돌아갑니다.)

&nbsp;
## GQA 메모리 배터리

메모리는 대부분의 KV 스토리지에 속합니다. 다음 KV 스토리지 크기를 공식적으로 사용하여 포를 찾을 수 있는 부품이 있습니다.

바이트 ≒ 배치_크기 × seqlen × (embed_dim / n_heads) × n_layers × 2 (K,V) × bytes_per_elem × n_kv_heads

이 폴더의 [memory_estimator_gqa.py](memory_estimator_gqa.py) 펼쳐져 있어 다양한 모델 구성에 적용하여 MHA를 빼면 GQA를 사용하여 다양한 메모리를 연습할 수 있습니다.

```bash
➜ uv run memory_estimator_gqa.py \
  --emb_dim 4096 --n_heads 32 --n_layers 32 \
  --context_length 32768 --n_kv_groups 4 \
  --batch_size 1 --dtype bf16
==== Config ====
context_length   : 32768
emb_dim          : 4096
n_heads          : 32
n_layers         : 32
n_kv_groups      : 4
batch_size       : 1
dtype            : bf16 (2 Bytes/elem)
head_dim         : 128
GQA n_kv_heads   : 8

==== KV-cache totals across all layers ====
MHA total KV cache  : 17.18 GB
GQA total KV cache  : 4.29 GB
Ratio (MHA / GQA)   : 4.00x
Savings (GQA vs MHA): 75.00%
```

MHA보다 GQA를 사용할 때의 효과는 확장 길이에 따라 다양한 키 값 그룹 크기에만 해당됩니다.

&nbsp;

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/gqa-memory/3.webp?4" alt="GQA" width="500px" />

&nbsp;

`uv run plot_memory_estimates_gqa.py`을 통해 아이디어를 공유할 수 있습니다.

&nbsp;
## GQA 코드 예

이 폴더의 [gpt_with_kv_mha.py](gpt_with_kv_mha.py) 및 [gpt_with_kv_gqa.py](gpt_with_kv_gqa.py파일)은 GPT 모델 구현의 경우 MHA 및 GQA 메모리 변환기를 표시하기 위해 사용할 수 있는 기능을 제공합니다.

GQA는 [Llama 3](../../ch05/07_gpt_to_llama), [Gemma 3](../../ch05/12_gemma3) 및 [Qwen3](../../ch05/11_qwen3) 자료에도 사용됩니다. 그러나 나비를 위해 이 폴더의 코드는 전통적으로 GQA를 사용하지 않는 GPT를 새로 수정합니다.

모델은 훈련되지 않은 것으로 간주됩니다. 그러나 5~7개의 표준 GPT 모델을 즉시 교체하여 사용하고 절단할 수 있습니다.

또한 이 구현에서는 [다른 섹션](../03_kv-cache)에 설명된 KV XML을 사용하여 메모리 저장도 더욱 중요합니다.

```bash
uv run gpt_with_kv_mha.py \
--max_new_tokens 32768 \
--n_heads 24 \
--n_layers 12

...

Time: 453.81 sec
72 tokens/sec
Max memory allocated: 1.54 GB
```

```bash
uv run gpt_with_kv_gqa.py \
--max_new_tokens 32768 \
--n_heads 24 \
--n_layers 12 \
--n_kv_groups 4

...

Time: 516.33 sec
63 tokens/sec
Max memory allocated: 0.63 GB
```

위 그래프처럼 큰 절감 효과를 볼 수 없는 이유는 두 가지입니다.

1. 모델이 합리적인 시간 내에 생성을 완료하도록 더 작은 구성을 사용합니다.
2. 더 중요한 것은 여기서는 주의 메커니즘뿐만 아니라 전체 모델을 살펴보고 있다는 것입니다. 모델의 완전 연결 레이어는 대부분의 메모리를 차지합니다(그러나 이는 별도의 분석을 위한 주제입니다).
