#많은머리주의(MLA)

이 자료는 일반 MHA(Multi-Head Attention)보다 MLA(Multi-Head Latent Attention)를 사용할 때 메모리 배터리 효과를 보여줍니다.

&nbsp;
## 소개

[../04_gqa](../04_gqa)에서는 MHA에 대한 처리 처리 방법으로 GQA(Grouped-Query Attention)에 대해 논의했습니다. 그리고 본본 연구(예: [원GQA 논문](https://arxiv.org/abs/2305.13245) 및 [Llama 2 논문](https://arxiv.org/abs/2307.09288))은 LLM 모델링 성능에서 MHA와 성능을 연구합니다.

이제 [DeepSeek V2, V3 및 R1](https://arxiv.org/abs/2412.19437)에서 사용되는 MLA(Multi-Head Latent Attention)는 KV 캐싱과 특히 매우 다양한 메모리 절약 전략을 제공합니다. MLA는 GQA와 같은 키 및 값 헤드를 공유하는 대신 키 및 값을 텐텐키로 만들기 전에 저차원 공간으로 압축합니다.

추론 시 이러한 압축된 텐서는 아래 그림과 같이 사용되기 전에 원래 크기로 다시 투영됩니다. 이는 추가 행렬 곱셈을 추가하지만 메모리 사용량을 줄입니다.

&nbsp;

![MLA](https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/mla-memory/1.webp)

&nbsp;

(참고로 쿼리도 압축되지만 추론이 아닌 훈련 중에만 압축됩니다.)

반복적으로 MLA는 DeepSeek V3의 새로운 기능이 아닙니다. [DeepSeek V2의 이전 버전](https://arxiv.org/abs/2405.04434)에서도 MLA를 사용(및 추가)에 추가됩니다. V2 논문에는 DeepSeek 팀이 GQA 대신 MLA를 선택하여 설명할 수 있는 몇 가지 흥미로운 내용이 포함되어 있습니다(아래 그림 참조).

&nbsp;

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/mla-memory/2.webp" alt="GQA" width="500px" />

&nbsp;

때문에 GQA는 MHA보다 성능이 좋기 때문에 MLA는 MHA보다 더 나은 모델 위 성능을 제공하므로 DeepSeek 팀이 GQA보다 MLA를 제외할 이유가 있습니다. (MLA와 GQA "토큰당 KV마"라고 하는 것과 비슷하고 흥미로운 것입니다!)

이 섹션을 요약하면 다음으로 구성 요소를 요약하기 전에 MLA는 KV 캐시 메모리 사용을 줄이면서 모델 성능 측면에서 MHA보다 더 나은 성능을 제공하는 영리한 기능입니다.

&nbsp;
## MLA 메모리 배터리

메모리는 대부분의 KV 스토리지에 속합니다. 다음 KV 스토리지 크기를 공식적으로 사용하여 포를 찾을 수 있는 부품이 있습니다.

바이트 ≒ 배치_크기 × seqlen × n_layers × latent_dim × bytes_per_elem

MHA KV 캐시와는 메모리를 다음으로 소모합니다.

바이트 ≒ 배치 크기 × seqlen × n_layers × embed_dim × 2 (K,V) × bytes_per_elem

MLA에서 "embed_dim × 2 (K,V)"를 "latent_dim"으로 줄인다는 의미입니다. 이전 그림에 있는 것처럼 전체 키 및 값이 벡터 대신에 압축된 표현만 저장하면 위주입니다.



이 폴더의 [memory_estimator_mla.py](memory_estimator_mla.py)를 확장하여 다양한 모델 구성에 적용하고 MHA를 제거하면 다양한 MLA를 사용하여 메모리와 호환할 수 있습니다.

```bash
➜ uv run memory_estimator_mla.py \
  --context_length 8192 \
  --emb_dim 2048 \
  --n_heads 24 \
  --n_layers 48 \
  --n_kv_groups 4 \
  --batch_size 1 \
  --dtype bf16 \
  --latent_dim 1024
==== Config ====
context_length   : 8192
emb_dim          : 2048
n_heads          : 24
n_layers         : 48
n_kv_groups      : 4
latent_dim       : 1024
batch_size       : 1
dtype            : bf16 (2 Bytes/elem)
head_dim         : 86
GQA n_kv_heads   : 6

==== KV-cache totals across all layers ====
MHA total KV cache  : 3.25 GB
GQA total KV cache  : 0.81 GB
MLA total KV cache  : 0.81 GB
Ratio (MHA / GQA)   : 4.00x
Savings (GQA vs MHA): 75.00%
Ratio (MHA / MLA)   : 4.03x
Savings (MLA vs MHA): 75.19%
```

위의 압축(`--emb_dim 2048 -> latent_dim 1024`)을 사용하면 GQA와 관련된 효과를 얻을 수 있습니다. 실제로는 조심스럽게 조사해야 합니다. `latent_dim`을 너무 많이 선택하면 디스플레이 성능에 영향을 미칠 수 있습니다(GQA에서 `n_kv_groups`을 너무 많이 선택하는 것과 같습니다).

MHA 대신 MLA를 사용할 때의 효과는 확장 길이의 공격으로 다양한 `latent_dim` 값에 대해 설명할 내용에 설명되어 있습니다.

&nbsp;

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/mla-memory/3.webp?2" alt="GQA" width="500px" />

&nbsp;

`uv run plot_memory_estimates_mla.py`을 통해 아이디어를 공유할 수 있습니다.



&nbsp;
## MLA 코드 예

이 폴더의 [gpt_with_kv_mha.py](gpt_with_kv_mha.py) 및 [gpt_with_kv_mla.py](gpt_with_kv_mla.py) 펼쳐짐은 GPT 프레임체에서 MHA 및 MLA 메모리 출력을 제공합니다.

여기 MLA 코드는 [https://huggingface.co/bird-of-paradise/deepseek-mla](https://huggingface.co/bird-of-paradise/deepseek-mla)를 형상화합니다.

MLA는 [GQA](../04_gqa)와 함께 할 수 있지만 실천하지 않습니다. (현재는 LLM이 이런 일을 하고 있다는 것을 알지 못합니다.)

또한 모델은 훈련되지 않은 내용을 생성합니다. 그러나 5~7개의 표준 GPT 모델을 즉시 교체하여 사용하고 절단할 수 있습니다.

마지막으로 이 구현에서는 [다른 섹션](../03_kv-cache)에 설명된 KV XML을 사용하므로 메모리 절약도 더욱 두드러집니다.

```bash
uv run gpt_with_kv_mha.py \
--max_new_tokens 32768 \
--n_heads 24 \
--n_layers 12 \
--emb_dim 768

...

Time: 453.81 sec
72 tokens/sec
Max memory allocated: 1.54 GB
```

```bash
uv run gpt_with_kv_mla.py \
--max_new_tokens 32768 \
--n_heads 24 \
--n_layers 12 \
--emb_dim 768 \
--latent_dim 192 # (768×2)/192 = 8× compression

...

Time: 487.21 sec
67 tokens/sec
Max memory allocated: 0.68 GB
```

위 그래프처럼 큰 절감 효과를 볼 수 없는 이유는 두 가지입니다.

1. 모델이 합리적인 시간 내에 생성을 완료하도록 더 작은 구성을 사용합니다.
2. 더 중요한 것은 여기서는 주의 메커니즘뿐만 아니라 전체 모델을 살펴보고 있다는 것입니다. 모델의 완전 연결 레이어는 대부분의 메모리를 차지합니다(그러나 이는 별도의 분석을 위한 주제입니다).
