# 그대로: KVC



**이 폴더는 GPT 모델에 KV멕시를 추가하는 것을 의미합니다.**

&nbsp;
## 개요

즉, KV 칩을 사용할 수 있게 되돌릴 수 있도록 기본 키(K) 및 값(V)을 사용할 수 있도록 응답을 생성할 수 있는 속도 향상이 가능합니다. 딘은 코드에 대해 교환을 추가하고 메모리 변환기를 사용하여 훈련할 수 없는 것입니다. 그러나 제한 속도 개선은 LLM을 배포할 때 메모리와 메모리 경우를 합칠 수 있는 값이 있는 코드입니다.

&nbsp;
## 작동 방식

LLM이 일부 텍스트를 생성하고 상상해 본 것 같습니다. 홈페이지로 LLM에 "Time flies"라는 위치가를 제공하는 가정을 결정합니다.

아래 그림은 키와 값 벡터가 강조 표시된 3장의 수정된 그래픽을 사용하여 기본 주의 점수 계산의 일부를 보여줍니다.

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/kv-cache/kv-cache-attn-1.png?3" width=800>

이제 2장과 4장에서 배웠듯이 LLM은 한 번에 하나의 단어(또는 의미)를 생성합니다. LLM이 "fast"라는 단어를 생성하여 다음 라운드에 대한 구성원이 "Time flies fast"가 존재합니다. 아래 그림에 설명되어 있습니다.

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/kv-cache/kv-cache-attn-2.png?3" width=800>

보시다시피, 이전 2개 수치를 비교한 결과 처음 두 토큰의 키와 값 벡터는 정확히 동일하므로 다음 토큰 텍스트 생성 라운드마다 이를 다시 계산하는 것은 낭비입니다.

따라서 KV 캐시의 아이디어는 재활용을 위해 이전에 생성된 키와 가치 벡터를 저장하는 자산 형태를 화하여 재계산을 방지하는 것입니다.

&nbsp;

## KV 형태를 구현합니다

KV 캐시를 구현하는 방법에는 여러 가지 작성 작성 작성 압축을 실행하는 것과 주요 개념이 각 생성 단계에서 재생되는 의미에 대한 키 값을 텐서만 소모한다는 것입니다.

저는 코드 가독성을 강조하는 간단한 것을 선택했습니다. 코드 변경 사항을 스크롤하여 구현 방법을 확인하는 것이 가장 쉬운 방법이라고 생각합니다.

이 폴더에는 두 개의 파일이 있습니다:

1. [`gpt_ch04.py`](gpt_ch04.py): LLM을 구현하고 간단한 텍스트 생성 기능을 실행하기 위해 3장과 4장에서 가져온 자체 주체
2. [`gpt_with_kv_cache.py`](gpt_with_kv_cache.py): 하지만 KV교를 구현하는 데 필요한 변경이 존재합니다.

다음 중 하나를 수행할 수 있습니다.

에이. [`gpt_with_kv_cache.py`](gpt_with_kv_cache.py) 파일을 변경하여 표시하는 `# NEW`섹션을 찾아보세요.

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/kv-cache/new-sections.png?3" width=800>

비. 변경 사항을 비교하려면 선택한 파일 비교 도구를 통해 두 코드 파일을 확인하세요.

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/kv-cache/file-diff.png?3" width=800>

구현 세부 사항을 요약하기 위해 다음은 간단한 연습입니다.

&nbsp;

### 1. 캐시 버퍼 등록

`MultiHeadAttention` 생성자 내부에 `cache_k` 및 `cache_v`라는 두 번째 저장 장치를 추가합니다. 이 메모는 여러 기간 동안 계속해서 가치와 가치를 유지합니다.

```python
self.register_buffer("cache_k", None)
self.register_buffer("cache_v", None)
```

&nbsp;

### 2. `use_cache` 공식을 사용하여 정방향 패스

다음으로 `use_cache` 인수를 허용하도록 `MultiHeadAttention` 클래스의 `forward` 방법을 확장합니다. 새로운 응답을 `keys_new`, `values_new` 및 `queries`에 프로젝트한 후 kv XML을 받아들이거나 캐시에 추가합니다.

```python
def forward(self, x, use_cache=False):
    b, num_tokens, d_in = x.shape

    keys_new = self.W_key(x)  # Shape: (b, num_tokens, d_out)
    values_new = self.W_value(x)
    queries = self.W_query(x)
    #...

    if use_cache:
        if self.cache_k is None:
            self.cache_k, self.cache_v = keys_new, values_new
        else:
            self.cache_k = torch.cat([self.cache_k, keys_new], dim=1)
            self.cache_v = torch.cat([self.cache_v, values_new], dim=1)
        keys, values = self.cache_k, self.cache_v
    else:
        keys, values = keys_new, values_new
        
    # ...
    
    num_tokens_Q = queries.shape[-2]
    num_tokens_K = keys.shape[-2]
    if use_cache:
        mask_bool = self.mask.bool()[
            self.ptr_current_pos:self.ptr_current_pos + num_tokens_Q, :num_tokens_K
        ]
        self.ptr_current_pos += num_tokens_Q
    else:
        mask_bool = self.mask.bool()[:num_tokens_Q, :num_tokens_K]
```

&nbsp;


### 3. 캐시 지우기

텍스트를 생성할 때 세션 기록(예: 텍스트 생성 호출) 사이에서 두 번째 이벤트를 모두 포함해야 합니다. 따라서 `MultiHeadAttention` 클래스에 참가하는 방법을 추가합니다.

```python
def reset_cache(self):
    self.cache_k, self.cache_v = None, None
    self.ptr_current_pos = 0
```

&nbsp;

### 4. 전체 모델에 `use_cache`

`MultiHeadAttention` 클래스가 변경되었습니다. 이제 `GPTModel` 클래스를 수정합니다. 먼저 시도하기 위해 위치 추적을 추가합니다.

```python
self.current_pos = 0
```

그런 다음 내부 블록 호출을 각 변환기를 통해 `use_cache`을 전달하는 적 세라믹 루프로 교체합니다.

```python
def forward(self, in_idx, use_cache=False):
    # ...
 
    if use_cache:
        pos_ids = torch.arange(
            self.current_pos, self.current_pos + seq_len,            
            device=in_idx.device, dtype=torch.long
        )
        self.current_pos += seq_len
    else:
        pos_ids = torch.arange(
            0, seq_len, device=in_idx.device, dtype=torch.long
        )
    
    pos_embeds = self.pos_emb(pos_ids).unsqueeze(0)
    x = tok_embeds + pos_embeds
    # ...
    for blk in self.trf_blocks:
        x = blk(x, use_cache=use_cache)
```

위의 변경 사항에는 `use_cache` 인수를 허용하도록 `TransformerBlock` 클래스에 대한 기존의 수정이 필요합니다.
```python
    def forward(self, x, use_cache=False):
        # ...
        self.att(x, use_cache=use_cache)
```

마지막으로 행복을 위해 모든 블록체인을 한 번에 지우기 위해 `GPTModel`에 고유한 데이터를 추가합니다.

```python
def reset_kv_cache(self):
    for blk in self.trf_blocks:
        blk.att.reset_cache()
    self.current_pos = 0
```

&nbsp;

### 5. 생성 시 캐시 사용하기

`GPTModel`, `TransformerBlock` 및 `MultiHeadAttention`가 변경된 전설로 전설을 생성하는 기능에서 KVBOX를 사용하는 방법은 다음과 같습니다.

```python
def generate_text_simple_cached(model, idx, max_new_tokens, 
                                context_size=None, use_cache=True):
    model.eval()
    ctx_len = context_size or model.pos_emb.num_embeddings

    with torch.no_grad():
        if use_cache:
            # Init cache with full prompt
            model.reset_kv_cache()
            logits = model(idx[:, -ctx_len:], use_cache=True)

            for _ in range(max_new_tokens):
                # a) pick the token with the highest log-probability (greedy sampling)
                next_idx = logits[:, -1].argmax(dim=-1, keepdim=True)
                # b) append it to the running sequence
                idx = torch.cat([idx, next_idx], dim=1)
                # c) feed model only the new token
                logits = model(next_idx, use_cache=True)
        else:
            for _ in range(max_new_tokens):
                logits = model(idx[:, -ctx_len:], use_cache=False)
                next_idx = logits[:, -1].argmax(dim=-1, keepdim=True)
                idx = torch.cat([idx, next_idx], dim=1)

    return idx
```

`logits = model(next_idx, use_cache=True)`을 통해 c)의 새로운 권리만 모델에 제공된다는 의미가 있습니다. 캐싱을 사용하지 않는 경우에는 사용할 수 없는 키와 값을 사용하여 전체 입력 `logits = model(idx[:, -ctx_len:], use_cache=False)`을 모델에 제공합니다.

&nbsp;

## 간단한 성능 비교

KV교체를 혁신한 후, 큰 질문은 실제로 실제로 큰 활동을 하는 작은 예입니다. 구현하기 위해 두 가지 파일을 Python 펼쳐보기로 볼 수 있습니다. 느낌 작은 124M 별도의 LLM을 실행하여 200개의 새 단위를 생성합니다(시작하기 위해 4-토큰 것을 "안녕하세요, 저는"이 제공됩니다).

```bash
pip install -r https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/refs/heads/main/requirements.txt

python gpt_ch04.py

python gpt_with_kv_cache.py
```

M4 칩(CPU)이 장착된 Mac Mini에서 결과는 다음과 같습니다.

|                        | 토큰/초 |
| ---------------------- | ---------- |
| `gpt_ch04.py` | 27 |
| `gpt_with_kv_cache.py` | 144 |

글쎄 작은 요 124M 종류의 소형 모델과 기능은 200개의 서로 다른 길이를 사용하여 ~5배의 속도를 기록했습니다. (이 속성은 코드가 인증을 위해 압축 CUDA 또는 MPS 속도를 최적화하여 수행합니다. 100% 반환하고 연결하는 대신 사전이 필요합니다.)

**참고:** 모델은 두 경우 모두 '횡설수설'을 생성합니다. 즉, 다음과 같은 텍스트가 생성됩니다.

> 출력 텍스트: 안녕하세요, 저는 Featureiman Byeswickattribute 논쟁 로거 Normandy Compton과 보어 ITVEGIN ministriessysics Kle function recountrictionchangingVirgin ASCIIgl ...

아직 모델을 훈련하지 않고 함께 했습니다. 다음 장에서는 모델을 훈련하며 훈련된 모델에서 KV 캐시를 사용하여(그러나 KV 코스프레는 허용되는 만큼 사용할 수 있습니다) 게임을 생성할 수 있습니다. 좋아하는 코드를 실제로 유지하기 위해 훈련하지 않은 모델을 사용합니다(r).

그러나 가장 중요한 것은 `gpt_ch04.py` 및 `gpt_with_kv_cache.py`이 정확히 같은 장르를 생성한다는 것입니다. KV가 위치를 알려줍니다. 즉, 다양한 결과를 얻을 수 있는 킹덤이 있습니다.


&nbsp;

## KV 코스프레의 장점과 특징

길이가 남에 따라 KV 코스프레의 장점과 특징은 다음과 주요 특징의 방식으로 더욱 두드러집니다.

- [좋음] **계산 부분 증가**: 캐싱이 없으면 *t* 단계의 주의는 새 쿼리를 이전 키 *t*와 비교해야 하기 때문에 접착 작업은 O(n²)로 2차적으로 확장됩니다. 쿠키를 사용하면 각 키와 가치가 한 번 소모되고 다음 재활용 가능해 전체 단계당이 절단기 O(n)으로 운영됩니다.

- [나의 즐거움] **메모리 입력이 훨씬 증가합니다**: 별도의 새 단위가 KV패드에 추가됩니다. 긴 수명과 더 큰 LLM의 경우 KV 캐시가 더 좋거나 또는 많은 양의(GPU) 메모리를 사용할 수 있습니다. 처리 방법으로 KV 캐시를 사용할 수 있지만, 로봇을 제거하는 것이 더 중요합니다(그러나 LLM을 배포할 수 있고 가치 있는 가치가 있을 수 있습니다).



&nbsp;
## KV를 구현해 보세요.

위의 KV 캐시에 대한 개념적 구현은 보호용 도움이 주로 코드가 존재하고 교육 목적에 비해 실제적인 위치(더 크고 더 긴 연결 길이)에 배포되어야 하기 때문에 더 많은 관심을 끌기 위해 최적화가 필요합니다.

&nbsp;
### 캐시 확장 시 흔히 발생하는 함정

- **메모리 조각화 및 반복에 따른다**: 등의 원리로 `torch.cat`을 통해 텐션 연결하면 거의 없는 메모리 및 재할당으로 인해 성능 병목 현상이 발생합니다.

- **메모리 메모리의 핸들확**: 적절한 처리가 없으면 KV 캐시 크기는 길기 때문에 사용이 가능합니다.

&nbsp;
#### 팁 1: 메모리 사전 할당

텐서를 반복적으로 연결하는 대신 예상되는 최대 시퀀스 길이를 기반으로 충분히 큰 텐서를 미리 할당할 수 있습니다. 이를 통해 일관된 메모리 사용이 보장되고 오버헤드가 줄어듭니다. 의사 코드에서는 다음과 같이 보일 수 있습니다.

```python
# Example pre-allocation for keys and values
max_seq_len = 1024  # maximum expected sequence length
cache_k = torch.zeros((batch_size, num_heads, max_seq_len, head_dim), device=device)
cache_v = torch.zeros((batch_size, num_heads, max_seq_len, head_dim), device=device)
```

추론하는 동안 사전 할당된 텐서의 조각에 간단히 쓸 수 있습니다.

&nbsp;
#### 팁 2: 슬라이딩 윈도우를 통해 캐시 자르기

GPU 메모리가 폭발하는 것을 방지하기 위해 흥미로운 잘림을 사용하는 것이 접근 방식을 담당할 수 있습니다. 이 창을 통해 쿠키의 마지막 `window_size`만 유지합니다.


```python
# Sliding window cache implementation
window_size = 512
cache_k = cache_k[:, :, -window_size:, :]
cache_v = cache_v[:, :, -window_size:, :]
```

&nbsp;
#### 실제 최적화

이러한 최적화는 [`gpt_with_kv_cache_optimized.py`](gpt_with_kv_cache_optimized.py) 파일에서 찾을 수 있습니다.


M4 칩(CPU)을 적합하게 200개 생성하기 위해 창 크기가 확장된 길이와 동일(동일한 결과를 저장하기 위해) 아래의 Mac Mini 코드는 다음과 같이 필요합니다.

|                                  | 토큰/초 |
| -------------------------------- | ---------- |
| `gpt_ch04.py` | 27 |
| `gpt_with_kv_cache.py` | 144 |
| `gpt_with_kv_cache_optimized.py` | 166 |

CUDA 장치는 작은 모델이기 때문에 이점을 제거하고 장치를 전송하고 통신하는 작은 모델에 대한 KV 캐시의 이점보다 훨씬 더 많이 사용됩니다.


&nbsp;
## 추가 리소스

1. [Qwen3 처음부터 KV 캐시 벤치마크](../../ch05/11_qwen3#pro-tip-2-speed-up-inference-with-compilation)
2. [Llama 3 처음부터 KV 캐시 벤치마크](../../ch05/07_gpt_to_llama/README.md#pro-tip-3-speed-up-inference-with-compilation)
3. [처음부터 LLM의 KV 캐시 이해 및 코딩](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms) -- 이 README에 대한 더 자세한 내용
