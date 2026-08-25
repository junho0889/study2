#인이어텐션(SWA)

이 자료는 일반 MHA(Multi-Head Attention)보다 SWA(Sliding Window Attention)를 사용할 때 메모리 배터리를 표시합니다.



&nbsp;
## 소개

빈것 어텐션(SWA)이란 무엇입니까? 정규 셀프 어텐션을 *전역* 어텐션 활동으로 생각하는 각하의 관계 요소가 다른 모든 관계 요소에 액세스할 수 있는 SWA를 *로컬* 어텐션으로 생각할 수 있습니다. 현재 쿼리 위치 주변에 크기를 제한하기 위한 기능이 있습니다. 아래 그림에 설명되어 있습니다.

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/swa-memory/1.webp?2" alt="Sliding Window Attention" width="500px" />

위의 그림에 참여하는 것처럼 모든 이전에 참여하는 대신에 관계를 갖는 것은 해당 위치의 고정된 크기의 창에서만 참여합니다. 이러한 국부적인 주의로 인해 KV의 크기가 크게 커졌습니다.

이 소개의 나머지 부분에서는 [../../ch05/12_gemma3](../../ch05/12_gemma3)에서 처음부터 구현되는 [Gemma 3](https://arxiv.org/abs/2503.19786)의 회원에서 SWA에 대해 설명하겠습니다.

치즈텐션은 원래 [2020년 LongFormer 논문 어어](https://arxiv.org/abs/2004.05150)에서 소개되었지만 Google의 Gemma에 초점을 맞추는 이유는 이 모델이 참여할 수 있는 어텐이 최근 커뮤니티 모델에서 유일하게 지원되는 방식으로 매우 좋아하는 모델들이 모델이기입니다.

[Gemma 2](https://arxiv.org/abs/2408.00118)는 경기장(슬라이딩) 레이어와 글로벌 어텐션 레이어를 1:1로 결합한 하이브리드 접근 방식을 사용했습니다. 각 의미는 4k 의미의 항목 창에 표시될 수 있습니다. 이 1:1 하이브리드를 사용하는 이유는 유일하게 주의만 사용하는 LLM이 제한적일 수 있기 때문에 너무 편안하고 글로벌한 범위를 배치하는 반대를 유지하기 위해 유익한 것입니다.

[Gemma 3](https://arxiv.org/abs/2503.19786)은 다른 방향으로 디자인을 진행했습니다. 내 장점과 전체 주의 레이어 사이에 5:1로 사용되었습니다. 5개의 외부 레이어마다 하나의 글로벌 레이어가 있음을 의미합니다. 또한 창빈 크기는 Gemma 2의 4096개 의미에서 Gemma 3의 1024개 의미로 처리되었습니다.

기후 변화에 따른 Gemma 3 기술의 연구에서는 이러한 변화가 전체 색상에 미한 영향을 미치고 있습니다. 즉, 다양한 기능을 갖춘 어텐션을 통해 놀라운 성능을 발휘할 수 있습니다.



&nbsp;
## 내부 메모리 어텐션(SWA)

메모리는 대부분의 KV 스토리지에 속합니다. 다음 KV 스토리지 크기를 공식적으로 사용하여 포를 찾을 수 있는 부품이 있습니다.

바이트 ≒ 배치_크기 × seqlen × (embed_dim / n_heads) × n_layers × 2 (K,V) × bytes_per_elem × n_kv_heads

SWA를 사용할 때 길이 길이(seqlen)를 창 크기로 대체합니다. 따라서 창 빈 주의를 사용할 때 KV 캐시 크기를 "W / seqlen"배로 줄입니다. (단순화를 위해 모든 레이어에서 사용하기 쉬운 어텐션입니다.)


이 폴더의 [memory_estimator_swa.py](memory_estimator_swa.py) 펼쳐짐을 사용하여 다양한 모델 구성에 적용하여 MHA를 다양한 베어링 SWA를 사용하여 캐시와 호환할 수 있습니다.

```bash
➜ uv run memory_estimator_swa.py \
  --emb_dim 4096 --n_heads 32 --n_layers 32 \
  --context_length 32768 --n_kv_groups 4 \
  --batch_size 1 --dtype bf16 \
  --sliding_window_size 1024 --swa_ratio "5:1"
==== Config ====
context_length         : 32768
sliding_window_size    : 1024
emb_dim                : 4096
n_heads                : 32
n_layers               : 32
n_kv_groups            : 4
batch_size             : 1
dtype                  : bf16 (2 Bytes/elem)
head_dim               : 128
GQA n_kv_heads         : 8
Effective SWA window W : 1024
Layer ratio (SWA:Full) : 5:1
Distributed layers     : 27 SWA, 5 FULL

==== KV-cache totals across all layers ====
MHA KV total           : 17.18 GB
GQA KV total           : 4.29 GB
MHA + SWA (Ratio: 5:1) : 3.14 GB
MHA + GQA (Ratio: 5:1) : 0.78 GB
```

Gemma 3은 GQA와 함께 SWA를 사용합니다.

MHA 대신 SWA를 사용할 때의 효과는 다양한 확장 길이에만 적용됩니다.

&nbsp;

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/swa-memory/4.webp?2" alt="SWA" width="800px" />

&nbsp;

다음을 통해 이 플롯을 재현할 수 있습니다.

```bash
uv run plot_memory_estimates_swa.py \
  --emb_dim 4096 --n_heads 48 --n_layers 36 \
  --batch_size 1 --dtype bf16 \
  --sliding_window_size 2048 --swa_ratio "5:1"
```


&nbsp;
## SWA 코드 예

이 폴더의 [gpt_with_kv_mha.py](gpt_with_kv_mha.py) 및 [gpt_with_kv_swa.py](gpt_with_kv_swa.py) 펼쳐는 GPT 형식 체어에서 MHA 및 SWA 메모리 카드를 충전하기 쉽게 제공합니다.

SWA는 MLA 및 GQA와 함께 사용할 수 있지만(앞서만 가능하도록) 기쁘게 여기기를 수행하지 않습니다.

모델은 훈련되지 않은 것으로 간주됩니다. 그러나 5~7개의 표준 GPT 모델을 즉시 교체하여 사용하고 절단할 수 있습니다.

또한 이 구현에서는 [다른 섹션](../03_kv-cache)에 설명된 KV XML을 사용하여 메모리 저장도 더욱 중요합니다.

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
uv run gpt_with_kv_swa.py \
--max_new_tokens 32768 \
--n_heads 24 \
--n_layers 12 \
--emb_dim 768 \
--sliding_window_size 1024 \
--sliding_window_stride 5   # like Gemma 3

...

Time: 514.38 sec
63 tokens/sec
Max memory allocated: 0.63 GB
```

위 그래프처럼 큰 절감 효과를 볼 수 없는 이유는 두 가지입니다.

1. 모델이 합리적인 시간 내에 생성을 완료하도록 더 작은 구성을 사용합니다.
2. 더 중요한 것은 여기서는 주의 메커니즘뿐만 아니라 전체 모델을 살펴보고 있다는 것입니다. 모델의 완전 연결 레이어는 대부분의 메모리를 차지합니다(그러나 이는 별도의 분석을 위한 주제입니다).
