# 타이어를 기호로 표시 Gated DeltaNet

최근 [Qwen3-Next](https://qwen.ai/blog?id=4074cca80393150c248e508aa62983f9cb7d27cd&from=research.latest-advancements-list) 및 [Kimi Linear](https://arxiv.org/abs/2510.26692)는 Attention 방송에 대한 것을 구현하는 것을 나타냅니다 제안했습니다. 확장 길이에 대해 2차 이동 대신 확장됩니다.

Qwen3-Next와 Kimi Linear는 모두 3:1로 사용합니다. 즉, 아래 그림과 같이 연결하는 Gated DeltaNet 변형을 사용하는 변형 블록 3개마다 전체 주의를 사용하는 블록이 하나라는 의미입니다.

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/gated_deltanet/01.webp" alt="Qwen3-Next versus Kimi Linear">



&nbsp;

## 소개 및 개요

Gated DeltaNet은 [Gated Delta Networks: Delta Rule로 Mamba2 개선](https://arxiv.org/abs/2412.06464) 커뮤니케이션의 확장을 포함하여 관심을 끌기 위해 노력하고 있습니다. Gated DeltaNet의 어떤 의미는 Mamba 스타일의 소수를 찾는 DeltaNet은 인도입니다.

Kimi Linear는 접근 Gated DeltaNet을 개선한 Kimi Delta Attention(KDA)을 통해 Qwen3-Next의 보안을 표시합니다. Qwen3-Next는 메모리 감쇠률을 제어하기 위해 스칼라 색상(주의 머리당 하나의 값)을 적용하는 반면, Kimi Linear는 해당 속성에 대한 경계에 대한 채널별 변환으로 대체됩니다. 저자에 대한 설명은 메모리에 더 많은 제어권을 제공하고 부품을 뒤집을 수 있습니다.

또한 전체 주의 부분의 경우 Kimi Linear는 Qwen3-Next의 처리 부분(기본적으로 출력 이벤트가 있는 표준 다중 헤드 주의 부분)을 줄눈 주의(MLA)로 대체합니다. DeepSeek V3/R1 섹션에서 토론 및 관련 MLA를 포함하는 추가 MB가 있습니다. (요약에 MLA는 키/값 공간을 압축하여 KV 캐시 크기를 줄입니다.)

Kimi Linear의 MLA는 카드를 사용하지 않습니다. 처리가를 표준으로 MLA와 함께 직접 처리할 수 있도록 지원하는 것입니다. 하지만 그들은 나중에 추가할 계획이라고 [언급](https://x.com/yzhang_cs/status/1984631714464088563)했습니다.

[../05_mla](../05_mla)에서 이미 MLA를 구현하고 이 자료는 Gated DeltaNet에도 있습니다.


&nbsp;
## 제한된 관심

Gated DeltaNet이 스스로 활동하기 시작하겠습니다. 이전 그림의 Qwen3-Next 조작의 상단 부분에서 수 볼 있는 Qwen3-Next는 "gated attention"을 사용합니다. 본질적으로 추가 시그모이드를 사용하는 전체 주의입니다.

이 설명은 3장의 `MultiHeadAttention` 기능에 추가로 외부 수정입니다.

```python
import torch
from torch import nn

class GatedMultiHeadAttention(nn.Module):
    def __init__(
        self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False
    ):
        super().__init__()
        assert d_out % num_heads == 0

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        ####################################################
        ### NEW: Add gate
        self.W_gate = nn.Linear(d_in, d_out, bias=qkv_bias)
        ####################################################
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)

        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1),
            persistent=False,
        )

    def forward(self, x):
        b, num_tokens, _ = x.shape
        queries = self.W_query(x)
        ####################################################
        ### NEW: Add gate
        gate = self.W_gate(x)
        ####################################################
        keys = self.W_key(x)
        values = self.W_value(x)

        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        attn_scores = queries @ keys.transpose(2, 3)

        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(
            mask_bool, torch.finfo(attn_scores.dtype).min
        )

        attn_weights = torch.softmax(
            attn_scores / (self.head_dim ** 0.5), dim=-1
        )
        attn_weights = self.dropout(attn_weights)

        context = (attn_weights @ values).transpose(1, 2)
        context = context.reshape(b, num_tokens, self.d_out)

        ####################################################
        ### NEW: Add gate
        context = context * torch.sigmoid(gate)
        ####################################################
        out = self.out_proj(context)
        return out
```



뭐, 그렇군요, 주의를 기울이는 것은 특별한 군 내부의 확장 기능을 사용하고 시그모이드를 적용하여 0과 1 사이로 유지한 다음 주의를 끌어고 곱합니다. 이 모델은 특정 기능을 동적으로 축소하거나 축소할 수 있습니다. Qwen3-Next 개발자는 이 치료에 도움이 되는 상태입니다. [상태](https://qwen.ai/blog?id=4074cca80393150c248e508aa62983f9cb7d27cd&from=research.latest-advancements-list):

> [...] 경고음은 Attention Sink 및 Massive Activation과 동일한 문제를 제거하는 모델 전체의 부품에 있습니다.


&nbsp;
## 게이트 델타넷

그렇다면 Gated DeltaNet은 무엇입니까? Gated DeltaNet(*Gated Delta Network*의 약자)은 Qwen3-Next의 더 많은 어텐션 레이어로, 표준 맥스 어텐션의 대안으로 확장되었습니다. 교통정보 이용가능성? [게이트 운영: 거래 규칙으로 Mamba2 개선](https://arxiv.org/abs/2412.06464)

Gated DeltaNet은 원래 Mamba2의 개선된 버전으로 복제된 복제, Mamba2의 Gated Decay 조정을 조정했습니다.

Mamba는 상태 공간 모델(변환기의 대안)이고, 공유해야 할 큰 주제입니다.

델타 규칙 부분은 메모리 상태로 사용되는 숨겨진 상태를 업데이트하기 위해 새 값과 예측 값 간의 차이(델타, Δ)를 계산하는 것을 의미합니다(자세한 내용은 나중에 설명).

(참고: 고전적인 기계 학습 클러스터를 분리하는 것은 이 자인 연결에서 소수 반응하는 Hebbian과 유사하다고 생각할 수 있습니다. "함께 움직이는 세포는 함께 있습니다."는 기본적으로 퍼셉트론 업데이트 조절 및 조정기 하강 기반 학습의 선구자이지만 감독자는 없습니다.)

Gated DeltaNet에는 그림과 같이 로지스틱 시그모이드 활성화 대신 SiLU를 사용한다는 점을 제외하면 Gated attention의 인터페이스와 인터페이스가 있습니다. (SiLU를 선택하면 표준 시그모이드에 상대적으로 가능성이 높을 가능성이 높습니다.)

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/gated_deltanet/02.webp" alt="Gated DeltaNet" width=500px>

그러나 위의 그림에 있는 것은 Gated DeltaNet의 "gated"에는 몇 가지 추가 모듈도 포함됩니다.

- `α`(감쇠 모듈)은 시간이 지남에 따라 메모리가 감쇠 전체에 비해 속도를 제어합니다.
- `β`(업데이트 대시보드)은 새 입력 상태를 어떻게 강화하게 만들 수 있는지 제어합니다.

코드에서 변형된 Gated DeltaNet의 변형된 버전(컨벌루션 변형 없음)은 다음과 같이 구현될 수 있습니다(코드는 [공식적]입니다. 형상](https://github.com/huggingface/transformers/blob/0ed6d51ae8ed3f4fafca67a983b8d75bc76cd51b/src/transformers/models/qwen3_next/modular_qwen3_next.py#L835), Qwen3 팀).

(일부 사건에서는 붕괴 분수를 `gk`(단계 k의 볼록)로 참조합니다. 여기 `exp(gk)`은 논문의 $\alpha_t$와 일치합니다. 이 관계를 엉터리로 유지하기 위해 아래 스니펫은 팽팽한 뭉치 `alpha_log`를 지수 붕괴 `alpha`에서 분리합니다.)


```python
import torch
from torch import nn
import torch.nn.functional as F

def l2norm(x, dim=-1, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)

class GatedDeltaNet(nn.Module):
    def __init__(
        self, d_in, d_out, dropout, num_heads, qkv_bias=False
    ):
        super().__init__()
        assert d_out % num_heads == 0

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        ####################################################
        ### NEW: Gates for delta rule and output gating
        self.W_gate = nn.Linear(d_in, d_out, bias=False)
        self.W_beta = nn.Linear(d_in, d_out, bias=False)

        # Note: The decay gate alpha corresponds to
        # A_log + W_alpha(x) + dt_bias
        self.W_alpha = nn.Linear(d_in, num_heads, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(num_heads))
        A_init = torch.empty(num_heads).uniform_(0, 16)
        self.A_log = nn.Parameter(torch.log(A_init))
        # We could implement this as
        # W_alpha = nn.Linear(d_in, num_heads, bias=True)
        # but the bias is separate for interpretability and
        # to mimic the official implementation

        self.norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        ####################################################

        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        b, num_tokens, _ = x.shape
        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)
        ####################################################
        ### NEW: Compute delta rule gates
        beta = torch.sigmoid(self.W_beta(x))
        alpha_log = -self.A_log.exp().view(1, 1, -1) * F.softplus(
            self.W_alpha(x) + self.dt_bias
        )
        alpha = alpha_log.exp()
        gate = self.W_gate(x)
        ####################################################

        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)
        beta = beta.view(b, num_tokens, self.num_heads, self.head_dim)
        gate = gate.view(b, num_tokens, self.num_heads, self.head_dim)  # NEW

        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)
        beta = beta.transpose(1, 2)
        gate = gate.transpose(1, 2)  # NEW

        ####################################################
        ### NEW: QKNorm-like normalization for delta rule
        queries = l2norm(queries, dim=-1) / (self.head_dim ** 0.5)
        keys = l2norm(keys, dim=-1)
        ####################################################

        S = x.new_zeros(b, self.num_heads, self.head_dim, self.head_dim)

        outs = []
        ####################################################
        ### NEW: Gated delta rule update
        for t in range(num_tokens):
            k_t = keys[:, :, t]
            q_t = queries[:, :, t]
            v_t = values[:, :, t]
            b_t = beta[:, :, t]
            a_t = alpha[:, t].unsqueeze(-1).unsqueeze(-1)

            S = S * a_t
            kv_mem = (S * k_t.unsqueeze(-1)).sum(dim=-2)
            delta = (v_t - kv_mem) * b_t
            S = S + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
            y_t = (S * q_t.unsqueeze(-1)).sum(dim=-2)
            ####################################################
            outs.append(y_t)

        context = torch.stack(outs, dim=2).transpose(1, 2).contiguous()
        context = context.view(b, num_tokens, self.num_heads, self.head_dim)

        ####################################################
        ### NEW: Apply RMSNorm and SiLU gate
        context = self.norm(context)
        context = context * F.silu(gate)
        ####################################################

        context = context.view(b, num_tokens, self.d_out)
        context = self.dropout(context)
        out = self.out_proj(context)
        return out
```

(단순화를 위해 코드가 가입을 밴드는 부분에 집약하기 위해 Qwen3-Next와 Kimi Linear가 사용하는 컨벌루션을 구성했습니다.)

따라서 위에서 볼 수 있듯이 표준(또는 제한) 주의에는 많은 차이가 있습니다.

Gated attention에서 모델은 모든 역할을 수행하는 주의를 집중합니다(모든 의미가 다른 모든 것에 관심을 갖고 살펴봅니다). 그런 다음 출력을 얻은 후 MB(시그모이드)가 해당 출력을 결정하는지 확인합니다. 이는 고정된 확장 길이에 따라 2차적으로 축소되는 일반 크기의 관련 제품 관계라는 것입니다.

다시 말해, 규모가 축소된 생성에 참여하는 것은 Max(QKᵀ)V로 제한됩니다. 여기에서 Q는 *n*x*d* 던지고, 여기 *n*은 입력할 수 있고 *d*는 임베딩 무게입니다. 따라서 QKᵀ는 *n*x*n* 능력 있는 가치가 V를 곱한 어텐션 *n*x*n*을 생성합니다.

```
attn_scores = queries @ keys.transpose(2, 3)

mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
attn_scores.masked_fill_(
    mask_bool, torch.finfo(attn_scores.dtype).min
)

attn_weights = torch.softmax(
    attn_scores / (self.head_dim ** 0.5), dim=-1
)

context = (attn_weights @ values).transpose(1, 2)
context = context.reshape(b, num_tokens, self.d_out)
```



<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/gated_deltanet/03.webp" alt="Quadratic attention" width=500px />

Gated DeltaNet에는 *n*x*n* 주의 매트릭스가 없습니다. 대신 모델을 대신 처리합니다. 각각의 새 추가 업데이트 실행 중 메모리(상태)를 유지합니다. 이런 부분이 있는 것입니다. 여기 `S`은 각 시간 단계 *t*에 대해 반복적으로 업데이트되는 상태입니다.

```python
S = x.new_zeros(b, self.num_heads, self.head_dim, self.head_dim)
outs = []

for t in range(num_tokens):
    k_t = keys[:, :, t]
    q_t = queries[:, :, t]
    v_t = values[:, :, t]
    b_t = beta[:, :, t]
    a_t = alpha[:, t].unsqueeze(-1).unsqueeze(-1)

    S = S * a_t
    kv_mem = (S * k_t.unsqueeze(-1)).sum(dim=-2)
    delta = (v_t - kv_mem) * b_t
    S = S + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
    y_t = (S * q_t.unsqueeze(-1)).sum(dim=-2)
```

그리고 게이트는 메모리가 변경되는 방식을 제어합니다.

- α(`alpha`)는 최고의 기억을 가능하게 지(감쇠)조절합니다.

- β(`beta`)는 시간 단계 *t*에서 현재 의미가 있는 메모리를 업데이트하는 정도를 조정합니다.

(그리고 위의 스니펫에 표시되지 않은 최종 출력 게이트는 게이트 어텐션과 유사하며 출력이 얼마나 유지되는지 제어합니다.)

따라서 Gated DeltaNet의 상태 업데이트는 순환 신경망(RNN)의 작동 방식과 동일합니다. 장점은 확장 길이에 따라 2차적으로 확장되는 대신에 루프를 통해 확장되는 것입니다.

이 반복 상태 업데이트의 단점은 일반적인(또는 게이트된) 주의에 비해 완전한 쌍별 주의에서 비롯되는 전역 컨텍스트 모델링 기능이 희생된다는 것입니다.

Gated DeltaNet은 어느 정도 축소하여 컨텍스트를 캡처할 수 있지만 메모리(*S*) 병목 처리를 전달해야 합니다. 해당 메모리는 크기가 고정되어 있어 더 많이 사용되는 과거 확장을 RNN과 관련하여 유일하게 숨겨진 상태로 압축됩니다.

이 Qwen3-Next 및 Kimi Linear는 All Attention 레이어를 DeltaNet 레이어로 대체하지 않고 3:1을 사용하는 이유입니다.

&nbsp;
## DeltaNet 메모리 배터리

이전 섹션에서는 확장 길이와 관련하여 2차 고정식 대신에 절단 부분에서 전체 주의에 비해 DeltaNet의 장점을 논의했습니다.

부츠의 또 다른 큰 장점은 DeltaNet 모듈이 KV넷을 일회용서 메모리가 습관적인 것입니다. (KV 캐싱에 대한 내용은 [../03_kv-cache](../03_kv-cache)를 참조하세요.) 대신에 문을 참조하여 크기 반복 상태를 유지하므로 메모리는 확장 길이에 따라 일정하게 유지됩니다.

일반 MHA(Multi-Head Attention)에 반대하는 경우 KV 캐시 크기를 다음과 같이 운동할 수 있습니다.

```
KV_cache_MHA ≈ batch_size × n_tokens × n_heads × d_head × 2 × bytes
```

(2배수가 있는 이유는 캐시에 저장하는 키와 값이 모두 있기 때문입니다.)

DeltaNet 버전이 포함된 경우는 다음과 같습니다.


```
KV_cache_DeltaNet = batch_size × n_heads × d_head × d_head × bytes
```

`KV_cache_DeltaNet` 메모리 크기에는 확장 길이(`n_tokens`)가 없습니다. 또한 별도의 키와 값 대신 저장하는 메모리 상태 S만 보증 `2 × bytes`은 `bytes`이입니다. 그러나 이제 여기 2차 `d_head × d_head`이라니 점에 의미가 있습니다. 귀하가 담당합니다.

```
S = x.new_zeros(b, self.num_heads, self.head_dim, self.head_dim)
```

그러나 일반적으로 머리 품질이 상대적으로 작기 때문에 걱정할 필요가 없습니다. 예를 들어 Qwen3-Next에서는 128입니다.

컨벌루션 편집이 포함된 부분 버전은 층 등을 포함하여 더 큰 크기이지만 위의 공식은 Gated DeltaNet의 주요 부분과 동기를 보여줍니다.

다음 도우미 스크립트를 통해 다양한 컨텍스트 길이에 대한 메모리 추정 및 절약을 시각화할 수 있습니다.

```bash
uv run plot_memory_estimates_gated_deltanet.py \
  --emb_dim 2048 \
  --n_heads 16 \
  --n_layers 48 \
  --dtype "bf16"
```

위의 경우 `head_dim`을 `emb_dim / n_heads`으로 노력합니다. 즉, 2048/16 = 128입니다.

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/gated_deltanet/plot.webp" alt="Gated DeltaNet scaling" width=500px>
