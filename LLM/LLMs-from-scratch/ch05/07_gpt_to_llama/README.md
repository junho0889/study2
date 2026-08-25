# GPT를 라마로 변환



이 폴더에는 다음 초대 조정 쓰기에 따라 4장과 5의 GPT 구현을 Meta AI의 Llama 활성화하여 변환하기 코드가 포함됩니다.

- [converting-gpt-to-llama2.ipynb](converting-gpt-to-llama2.ipynb): GPT를 Llama 2 7B로 연결하고 Meta AI에서 사전 훈련된 킹을 로드하는 코드가 포함되어 있습니다.
- [converting-llama2-to-llama3.ipynb](converting-llama2-to-llama3.ipynb): Llama 2 모델을 Llama 3, Llama 3.1 및 Llama 3.2로 변환하는 코드가 포함되어 있습니다.
- [standalone-llama32.ipynb](standalone-llama32.ipynb): Llama 3.2를 구현하는 대칭형 노트북

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/gpt-to-llama/gpt-and-all-llamas.webp">


&nbsp;
### `llms-from-scratch`인증을 통해 Llama 3.2 사용

Llama 3.2 1B 및 3B 모델을 쉽게 사용하려면 [pkg/llms_from_scratch](../../pkg/llms_from_scratch)에 있는 이 소스의 소스 코드를 기반으로 하는 `llms-from-scratch` PyPI 클러스터를 사용할 수도 있습니다.

&nbsp;
#### 1) 설치

```bash
pip install llms_from_scratch blobfile
```

(토큰나이저를 로드하려면 `blobfile`이 필요합니다.)

&nbsp;
#### 2) 모델 및 텍스트 생성 설정

사용할 모델을 지정합니다.

```python
MODEL_FILE = "llama3.2-1B-instruct.pth"
# MODEL_FILE = "llama3.2-1B-base.pth"
# MODEL_FILE = "llama3.2-3B-instruct.pth"
# MODEL_FILE = "llama3.2-3B-base.pth"
```

사용자가 정의할 수 있는 기본 텍스트 생성 설정입니다. 엔터테인먼트가 8192라는 의미의 텍스트 크기에는 텍스트 생성의 경우 약 3GB의 VRAM이 필요합니다.

```python
# Text generation settings
if "instruct" in MODEL_FILE:
    PROMPT = "What do llamas eat?"
else:
    PROMPT = "Llamas eat"

MAX_NEW_TOKENS = 150
TEMPERATURE = 0.
TOP_K = 1
```

&nbsp;
#### 3) 웨이트 다운로드 및 로딩

위의 모델 선택에 따라 가중치 파일이 자동으로 다운로드됩니다.

```python
import os
import requests

url = f"https://huggingface.co/rasbt/llama-3.2-from-scratch/resolve/main/{MODEL_FILE}"

if not os.path.exists(MODEL_FILE):
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()
    with open(MODEL_FILE, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
    print(f"Downloaded to {MODEL_FILE}")
```

그러면 모델 가중치가 다음과 같이 로드됩니다.

```python
import torch
from llms_from_scratch.llama3 import Llama3Model

if "1B" in MODEL_FILE:
    from llms_from_scratch.llama3 import LLAMA32_CONFIG_1B as LLAMA32_CONFIG
elif "3B" in MODEL_FILE:
    from llms_from_scratch.llama3 import LLAMA32_CONFIG_3B as LLAMA32_CONFIG
else:
    raise ValueError("Incorrect model file name")

model = Llama3Model(LLAMA32_CONFIG)
model.load_state_dict(torch.load(MODEL_FILE, weights_only=True, map_location="cpu"))

device = (
    torch.device("cuda") if torch.cuda.is_available() else
    torch.device("mps") if torch.backends.mps.is_available() else
    torch.device("cpu")
)
model.to(device)
```

&nbsp;
#### 4) 토크나이저 초기화

다음 코드는 토크나이저를 다운로드하고 초기화합니다.

```python
from llms_from_scratch.llama3 import Llama3Tokenizer, ChatFormat, clean_text

TOKENIZER_FILE = "tokenizer.model"

url = f"https://huggingface.co/rasbt/llama-3.2-from-scratch/resolve/main/{TOKENIZER_FILE}"

if not os.path.exists(TOKENIZER_FILE):
    urllib.request.urlretrieve(url, TOKENIZER_FILE)
    print(f"Downloaded to {TOKENIZER_FILE}")
    
tokenizer = Llama3Tokenizer("tokenizer.model")

if "instruct" in MODEL_FILE:
    tokenizer = ChatFormat(tokenizer)
```

&nbsp;
#### 5) 텍스트 생성

마지막으로 다음 코드를 통해 텍스트를 생성할 수 있습니다.

```python
import time

from llms_from_scratch.ch05 import (
    generate,
    text_to_token_ids,
    token_ids_to_text
)

torch.manual_seed(123)

start = time.time()

token_ids = generate(
    model=model,
    idx=text_to_token_ids(PROMPT, tokenizer).to(device),
    max_new_tokens=MAX_NEW_TOKENS,
    context_size=LLAMA32_CONFIG["context_length"],
    top_k=TOP_K,
    temperature=TEMPERATURE
)

total_time = time.time() - start
print(f"Time: {total_time:.2f} sec")
print(f"{int(len(token_ids[0])/total_time)} tokens/sec")

if torch.cuda.is_available():
    max_mem_bytes = torch.cuda.max_memory_allocated()
    max_mem_gb = max_mem_bytes / (1024 ** 3)
    print(f"Max memory allocated: {max_mem_gb:.2f} GB")

output_text = token_ids_to_text(token_ids, tokenizer)

if "instruct" in MODEL_FILE:
    output_text = clean_text(output_text)

print("\n\nOutput text:\n\n", output_text)
```

Llama 3.2 1B Instruct 모델을 사용할 때 출력은 동일해야 합니다.

```
Time: 3.17 sec
50 tokens/sec
Max memory allocated: 2.91 GB


Output text:

 Llamas are herbivores, which means they primarily eat plants. Their diet consists mainly of:

1. Grasses: Llamas love to graze on various types of grasses, including tall grasses and grassy meadows.
2. Hay: Llamas also eat hay, which is a dry, compressed form of grass or other plants.
3. Alfalfa: Alfalfa is a legume that is commonly used as a hay substitute in llama feed.
4. Other plants: Llamas will also eat other plants, such as clover, dandelions, and wild grasses.

It's worth noting that the specific diet of llamas can vary depending on factors such as the breed,
```

&nbsp;
#### 전문가 팁 1: FlashAttention으로 속도 향상

`Llama3Model`을(를) 사용하는 대신 `Llama3ModelFast`을 중단식으로 대체할 수 있습니다. 내용을 관찰하다 [pkg/llms_from_scratch/llama3.py](../../pkg/llms_from_scratch/llama3.py) 코드를 살펴봅니다.

`Llama3ModelFast`은 `GroupedQueryAttention` 모듈의 처음부터 확장된 내적을 코드 코드 코드 Ampere GPU 이상에서 `FlashAttention`을 사용하는 PyTorch의 `scaled_dot_product`로 대체합니다.

다음 표는 A100의 성능을 보여줍니다.

|                 | 토큰/초 | 메모리 |
| --------------- | ---------- | ------- |
| Llama3모델 | 42 | 2.91GB |
| Llama3Model빠른 | 54 | 2.91GB |

&nbsp;
#### 전문가 팁 2: 컴파일을 통해 추론 속도 향상


최대 4배의 속도 향상을 위해서는 교체하십시오.

```python
model.to(device)
```

~와 함께

```python
model = torch.compile(model)
model.to(device)
```

참고: 아파할 때 수 분의 변동이 발생하며 속도 회복은 첫 번째 `generate` 이후에 적용됩니다.

다음 표는 결과적인 `generate`통화에 대한 A100의 성능을 보여줍니다.

|                 | 토큰/초 | 메모리 |
| --------------- | ---------- | ------- |
| Llama3모델 | 170 | 3.12GB |
| Llama3Model빠른 | 177 | 3.61GB |

&nbsp;
#### 전문가 팁 3: 컴파일을 통해 추론 속도 향상

CPU에서 모델을 교체할 때 KV Fish `Llama3Model` 드롭인 교체를 사용하면 성능을 크게 늘릴 수 있습니다. (KV 캐시에 대해 자세히 알아보려면 내 [처음부터 LLM의 KV 캐시 이해 및 코딩](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms) 기사를 참조하세요.)

```python
from llms_from_scratch.kv_cache.llama3 import Llama3Model
from llms_from_scratch.kv_cache.generate import generate_text_simple

model = Llama3Model(LLAMA32_CONFIG)
# ...
token_ids = generate_text_simple(
    model=model,
    idx=text_to_token_ids(PROMPT, tokenizer).to(device),
    max_new_tokens=MAX_NEW_TOKENS,
    context_size=LLAMA32_CONFIG["context_length"],
)
```

최대 메모리는 조정하기 부담하기 쉽기 때문에 Nvidia CUDA 장치에만 포함되어 있습니다. 그러나 다른 장치의 메모리 변경은 특정 형식을 사용하여 테스트할 수 있습니다. KV 캐시 메모리는 생성된 150개 관련 콘텐츠에 대해 처리를 훨씬 덜 처리합니다.

| 모델 | 모드 | 하드웨어 | 대신/초 | GPU 메모리(VRAM) |
| ----------- | ----------------- | --------------- | ---------- | ----------------- |
| Llama3모델 | 교육 | 맥 미니 M4 CPU | 1 | - |
| Llama3모델 | 교육편성 | 맥 미니 M4 CPU | 1 | - |
| Llama3모델 | KV멕시 | 맥 미니 M4 CPU | 68 | - |
| Llama3모델 | KV젤리됨 | 맥 미니 M4 CPU | 86 | - |
|             |                   |                 |            |                   |
| Llama3모델 | 교육 | 맥 미니 M4 GPU | 15 | - |
| Llama3모델 | 교육편성 | 맥 미니 M4 GPU | 오류 | - |
| Llama3모델 | KV멕시 | 맥 미니 M4 GPU | 62 | - |
| Llama3모델 | KV젤리됨 | 맥 미니 M4 GPU | 오류 | - |
|             |                   |                 |            |                   |
| Llama3모델 | 교육 | 엔비디아 A100 GPU | 42 | 2.91GB |
| Llama3모델 | 교육편성 | 엔비디아 A100 GPU | 170 | 3.12GB |
| Llama3모델 | KV멕시 | 엔비디아 A100 GPU | 58 | 2.87GB |
| Llama3모델 | KV젤리됨 | 엔비디아 A100 GPU | 161 | 3.61GB |

위의 모든 설정은 동일한 텍스트 출력을 생성하도록 테스트되었습니다.
