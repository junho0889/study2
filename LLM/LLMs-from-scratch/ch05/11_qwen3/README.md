# Qwen3 처음부터

이 폴더에 있는 이 [standalone-qwen3.ipynb](standalone-qwen3.ipynb) Jupyter 노트북에는 Qwen3 0.6B, 1.7B, 4B, 8B 및 32B의 처음부터 구현이 포함되어 있습니다.

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/qwen/qwen-overview.webp">


이 폴더에 있는 이 [standalone-qwen3-moe.ipynb](standalone-qwen3-moe.ipynb) 및 [standalone-qwen3-moe-plus-kvcache.ipynb](standalone-qwen3-moe-plus-kvcache.ipynb) Jupyter 노트북에는 다음을 포함하여 30B-A3B MoE(Mixture-of-Experts)의 처음부터 구현이 포함되어 있습니다. 그렇죠. 죠. 죠. 죠. 죠. 사고, 교육 및 코더 변형.

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/qwen/qwen3-coder-flash-overview.webp?123" width="430px">

&nbsp;
# Qwen3 처음부터 코드

이 폴더의 독립형 노트북에는 선형 방식으로 처음부터 시작되는 코드가 포함되어 있습니다.

1. [standalone-qwen3.ipynb](standalone-qwen3.ipynb): 부가 기능이 없는 높은 Qwen3 모델
2. [standalone-qwen3-plus-kvcache.ipynb](standalone-qwen3-plus-kvcache.ipynb): 제한적으로 더 나은 공유를 위해 KV 캐시를 사용합니다.
3. [standalone-qwen3-moe.ipynb](standalone-qwen3-moe.ipynb): 첫 번째 노트북과 확장하지만 MoE(Mixture-of-Experts) 변형
4. [standalone-qwen3-moe-plus-kvcache.ipynb](standalone-qwen3-moe-plus-kvcache.ipynb): 동일하지만 더 나은 사용을 위해 KV멕을 허용합니다.

또는 아래 설명에 따라 찾을 수 있는 Python 패키지 [여기](../../pkg/llms_from_scratch/)(단위 테스트 및 CI 포함)로 코드를 구성했습니다.

&nbsp;
# 훈련

`Qwen3Model` 클래스는 `GPTModel` 클래스와 움직이는 스타일로 구현되는 5의 학습 6장 및 7의 조정을 교체용으로 사용할 수 있습니다.


&nbsp;
# `llms-from-scratch`패키지를 통해 Qwen3 사용

Qwen3 처음부터 구현을 쉽게 사용하려면 [pkg/llms_from_scratch](../../pkg/llms_from_scratch)에 있는 이 소스를 기반으로 `llms-from-scratch` PyPI 집합을 사용할 수도 있습니다.

&nbsp;
#### 1) 설치

```bash
pip install llms_from_scratch tokenizers
```

&nbsp;
#### 2) 모델 및 텍스트 생성 설정

사용할 모델을 지정합니다.

```python
USE_REASONING_MODEL = True
# Uses the base model if USE_REASONING_MODEL = False

USE_INSTRUCT_MODEL = False
# Uses the instruct mode (without reasoning) if 
# USE_REASONING_MODEL = True
# USE_INSTRUCT_MODEL = True
# This setting does have no effect if USE_REASONING_MODEL = False


# Use
# USE_REASONING_MODEL = True
# For Qwen3 Coder Flash model as well
```

사용자가 정의할 수 있는 기본 텍스트 생성 설정입니다. 150개의 의미를 사용하면 0.6B 모델에는 약 1.5GB 메모리가 필요합니다.

```python
MAX_NEW_TOKENS = 150
TEMPERATURE = 0.
TOP_K = 1
```

&nbsp;
#### 3a) 0.6B 모델의 다운로드 및 로드

다음은 위의 사진 선택(추추 또는 기반)을 기반으로 해당 파일을 자동으로 다운로드합니다. 이 섹션에서는 0.6B 모델에 충격을 줄 것입니다. 더 큰 모델(1.7B, 4B, 8B 또는 32B)로 작업하려면 이 섹션을 건너뛰고 섹션 3b)를 계속하세요.

```python
from llms_from_scratch.qwen3 import download_from_huggingface

repo_id = "rasbt/qwen3-from-scratch"

if USE_REASONING_MODEL:
    filename = "qwen3-0.6B.pth"
    local_dir = "Qwen3-0.6B"    
else:
    filename = "qwen3-0.6B-base.pth"   
    local_dir = "Qwen3-0.6B-Base"

download_from_huggingface(
    repo_id=repo_id,
    filename=filename,
    local_dir=local_dir
)
```

그러면 모델 가중치가 다음과 같이 로드됩니다.

```python
from pathlib import Path
import torch

from llms_from_scratch.qwen3 import Qwen3Model, QWEN_CONFIG_06_B

model_file = Path(local_dir) / filename

model = Qwen3Model(QWEN_CONFIG_06_B)
model.load_state_dict(torch.load(model_file, weights_only=True, map_location="cpu"))

device = (
    torch.device("cuda") if torch.cuda.is_available() else
    torch.device("mps") if torch.backends.mps.is_available() else
    torch.device("cpu")
)
model.to(device);
```

&nbsp;
#### 3b) 더 큰 Qwen 사진 다운로드 및 로드

더 큰 Qwen 모델(예: 1.7B, 4B, 8B 또는 32B)로 하는 파티에 관심이 있는 경우 줄기세포가 필요한 경우 3a) 아래의 대신에 다음 코드를 사용하시기 바랍니다.

```bash
pip install safetensors huggingface_hub
```

다음 코드를 사용하시기 바랍니다(`USE_MODEL`을 적절하게 변경하여 원하는 모델 크기를 선택하시기 바랍니다).

```python
USE_MODEL = "1.7B"

if USE_MODEL == "1.7B":
    from llms_from_scratch.qwen3 import QWEN3_CONFIG_1_7B as QWEN3_CONFIG
elif USE_MODEL == "4B":
    from llms_from_scratch.qwen3 import QWEN3_CONFIG_4B as QWEN3_CONFIG
elif USE_MODEL == "8B":
    from llms_from_scratch.qwen3 import QWEN3_CONFIG_8B as QWEN3_CONFIG
elif USE_MODEL == "14B":
    from llms_from_scratch.qwen3 import QWEN3_CONFIG_14B as QWEN3_CONFIG
elif USE_MODEL == "32B":
    from llms_from_scratch.qwen3 import QWEN3_CONFIG_32B as QWEN3_CONFIG
elif USE_MODEL == "30B-A3B":
    from llms_from_scratch.qwen3 import QWEN3_CONFIG_30B_A3B as QWEN3_CONFIG
else:
    raise ValueError("Invalid USE_MODEL name.")
    
repo_id = f"Qwen/Qwen3-{USE_MODEL}"
local_dir = f"Qwen3-{USE_MODEL}"

if not USE_REASONING_MODEL:
  repo_id = f"{repo_id}-Base"
  local_dir = f"{local_dir}-Base"
```

이제 `model`에 로드됩니다.

```python
from llms_from_scratch.qwen3 import (
    Qwen3Model,
    download_from_huggingface_from_snapshots,
    load_weights_into_qwen
)

device = (
    torch.device("cuda") if torch.cuda.is_available() else
    torch.device("mps") if torch.backends.mps.is_available() else
    torch.device("cpu")
)

with device:
    model = Qwen3Model(QWEN3_CONFIG)

weights_dict = download_from_huggingface_from_snapshots(
    repo_id=repo_id,
    local_dir=local_dir
)
load_weights_into_qwen(model, QWEN3_CONFIG, weights_dict)
model.to(device)  # only required for the MoE models
del weights_dict  # delete weight dictionary to free up disk space
```


&nbsp;

#### 4) 토크나이저 초기화

다음 코드는 토크나이저를 다운로드하고 초기화합니다.

```python
from llms_from_scratch.qwen3 import Qwen3Tokenizer

if USE_REASONING_MODEL:
    tok_filename = "tokenizer.json"    
else:
    tok_filename = "tokenizer-base.json"   

tokenizer = Qwen3Tokenizer(
    tokenizer_file_path=tokenizer_file_path,
    repo_id=repo_id,
    apply_chat_template=USE_REASONING_MODEL,
    add_generation_prompt=USE_REASONING_MODEL,
    add_thinking=not USE_INSTRUCT_MODEL
)
```



&nbsp;

#### 5) 텍스트 생성

마지막으로 다음 코드를 통해 텍스트를 생성할 수 있습니다.

```python
prompt = "Give me a short introduction to large language models."
input_token_ids = tokenizer.encode(prompt)
```





```python
from llms_from_scratch.ch05 import generate
import time

torch.manual_seed(123)

start = time.time()

output_token_ids = generate(
    model=model,
    idx=torch.tensor(input_token_ids, device=device).unsqueeze(0),
    max_new_tokens=150,
    context_size=QWEN_CONFIG_06_B["context_length"],
    top_k=1,
    temperature=0.
)

total_time = time.time() - start
print(f"Time: {total_time:.2f} sec")
print(f"{int(len(output_token_ids[0])/total_time)} tokens/sec")

if torch.cuda.is_available():
    max_mem_bytes = torch.cuda.max_memory_allocated()
    max_mem_gb = max_mem_bytes / (1024 ** 3)
    print(f"Max memory allocated: {max_mem_gb:.2f} GB")

output_text = tokenizer.decode(output_token_ids.squeeze(0).tolist())

print("\n\nOutput text:\n\n", output_text + "...")
```

Qwen3 0.6B를 인증할 때 동의해야 합니다(A100에서 실행됨).

```
Time: 6.35 sec
25 tokens/sec
Max memory allocated: 1.49 GB


Output text:

 <|im_start|>user
Give me a short introduction to large language models.<|im_end|>
Large language models (LLMs) are advanced artificial intelligence systems designed to generate human-like text. They are trained on vast amounts of text data, allowing them to understand and generate coherent, contextually relevant responses. LLMs are used in a variety of applications, including chatbots, virtual assistants, content generation, and more. They are powered by deep learning algorithms and can be fine-tuned for specific tasks, making them versatile tools for a wide range of industries.<|endoftext|>Human resources department of a company is planning to hire 100 new employees. The company has a budget of $100,000 for the recruitment process. The company has a minimum wage of $10 per hour. The company has a total of...
```



더 큰 모델의 경우 각 토큰이 생성되자마자 인쇄하는 스트리밍 변형을 선호할 수 있습니다.

```python
from llms_from_scratch.generate import generate_text_simple_stream

input_token_ids_tensor = torch.tensor(input_token_ids, device=device).unsqueeze(0)

for token in generate_text_simple_stream(
    model=model,
    token_ids=input_token_ids_tensor,
    max_new_tokens=150,
    eos_token_id=tokenizer.eos_token_id
):
    token_id = token.squeeze(0).tolist()
    print(
        tokenizer.decode(token_id),
        end="",
        flush=True
    )
```

```
 <|im_start|>user
Give me a short introduction to large language models.<|im_end|>
Large language models (LLMs) are advanced artificial intelligence systems designed to generate human-like text. They are trained on vast amounts of text data, allowing them to understand and generate coherent, contextually relevant responses. LLMs are used in a variety of applications, including chatbots, virtual assistants, content generation, and more. They are powered by deep learning algorithms and can be fine-tuned for specific tasks, making them versatile tools for a wide range of industries.<|endoftext|>Human resources department of a company is planning to hire 100 new employees. The company has a budget of $100,000 for the recruitment process. The company has a minimum wage of $10 per hour. The company has a total of...
```



&nbsp;

#### 전문가 팁 1: 컴파일을 통해 추론 속도 향상


최대 4배의 속도 향상을 위해서는 교체하십시오.

```python
model.to(device)
```

~와 함께

```python
model.to(device)
model = torch.compile(model)
```

참고: 아파할 때 수 분의 변동이 발생하며 속도 회복은 첫 번째 `generate` 이후에 적용됩니다.

다음 표는 결과적인 `generate`통화에 대한 A100의 성능을 보여줍니다.

|                          | 하드웨어 | 토큰/초 | 메모리 |
| ------------------------ | ----------------|----------- | -------- |
| Qwen3모델 6억 | 엔비디아 A100 GPU | 25 | 1.49GB |
| Qwen3Model 0.6B 롤러 | 엔비디아 A100 GPU | 107 | 1.99GB |


&nbsp;
#### 전문가 팁 2: KV 플래시로 복원 속도 개선

CPU에서 모델을 교체할 때 KV Fish `Qwen3Model` 드롭인 교체를 사용하면 성능을 크게 활용할 수 있습니다. (KV 캐시에 대해 자세히 알아보려면 내 [처음부터 LLM의 KV 캐시 이해 및 코딩](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms) 기사를 참조하세요.)

```python
from llms_from_scratch.kv_cache.qwen3 import Qwen3Model
from llms_from_scratch.kv_cache.generate import generate_text_simple

model = Qwen3Model(QWEN_CONFIG_06_B)
# ...
token_ids = generate_text_simple(
    model=model,
    idx=text_to_token_ids(PROMPT, tokenizer).to(device),
    max_new_tokens=MAX_NEW_TOKENS,
    context_size=QWEN_CONFIG_06_B["context_length"],
)
```

최대 메모리는 조정하기 부담하기 쉽기 때문에 Nvidia CUDA 장치에만 포함되어 있습니다. 그러나 다른 장치의 메모리 변경은 특정 형식을 사용하여 테스트할 수 있습니다. KV 캐시 메모리는 생성된 150개 관련 콘텐츠에 대해 처리를 훨씬 덜 처리합니다.

| 모델 | 모드 | 하드웨어 | 대신/초 | GPU 메모리(VRAM) |
| --------------- | ----------------- | --------------- | ---------- | ----------------- |
| Qwen3모델 6억 | 교육 | 맥 미니 M4 CPU | 1 | - |
| Qwen3모델 6억 | 교육편성 | 맥 미니 M4 CPU | 1 | - |
| Qwen3모델 6억 | KV멕시 | 맥 미니 M4 CPU | 80 | - |
| Qwen3모델 6억 | KV젤리됨 | 맥 미니 M4 CPU | 137 | - |
|                 |                   |                 |            |                   |
| Qwen3모델 6억 | 교육 | 맥 미니 M4 GPU | 21 | - |
| Qwen3모델 6억 | 교육편성 | 맥 미니 M4 GPU | 오류 | - |
| Qwen3모델 6억 | KV멕시 | 맥 미니 M4 GPU | 28 | - |
| Qwen3모델 6억 | KV젤리됨 | 맥 미니 M4 GPU | 오류 | - |
|                 |                   |                 |            |                   |
| Qwen3모델 6억 | 교육 | 엔비디아 A100 GPU | 26 | 1.49GB |
| Qwen3모델 6억 | 교육편성 | 엔비디아 A100 GPU | 107 | 1.99GB |
| Qwen3모델 6억 | KV멕시 | 엔비디아 A100 GPU | 25 | 1.47GB |
| Qwen3모델 6억 | KV젤리됨 | 엔비디아 A100 GPU | 90 | 1.48GB |

위의 모든 설정은 동일한 텍스트 출력을 생성하도록 테스트되었습니다.



&nbsp;

#### 전문가 팁 3: 일괄 추론

일괄 추론을 통해 처리량을 더욱 늘릴 수 있습니다. 일대일 비교는 아니지만 이제 더 많은 수의 입력 시퀀스로 추론을 실행하고 있으므로 메모리 사용량 증가에 대비해 초당 토큰 처리량이 증가합니다.

프롬프트 준비와 관련하여 약간의 코드 수정만 필요합니다. 예를 들어 아래 일괄 프롬프트를 살펴보세요.

```python
from llms_from_scratch.ch04 import generate_text_simple
from llms_from_scratch.qwen3 import Qwen3Model, QWEN_CONFIG_06_B
# ...

prompts = [
    "Give me a short introduction to neural networks.",
    "Give me a short introduction to machine learning.",
    "Give me a short introduction to deep learning models.",
    "Give me a short introduction to natural language processing.",
    "Give me a short introduction to generative AI systems.",
    "Give me a short introduction to transformer architectures.",
    "Give me a short introduction to supervised learning methods.",
    "Give me a short introduction to unsupervised learning.",
]

tokenized_prompts = [tokenizer.encode(p) for p in prompts]
max_len = max(len(t) for t in tokenized_prompts)
padded_token_ids = [
    t + [tokenizer.pad_token_id] * (max_len - len(t)) for t in tokenized_prompts
]
input_tensor = torch.tensor(padded_token_ids).to(device)

output_token_ids = generate_text_simple(
    model=model,
    idx=input_tensor,
    max_new_tokens=150,
    context_size=QWEN_CONFIG_06_B["context_length"],
)
```

KV 베타 버전의 코드는 다음과 동일한 삭제인 대체용으로만 제외됩니다.

```python
from llms_from_scratch.kv_cache_batched.generate import generate_text_simple
from llms_from_scratch.kv_cache_batched.qwen3 import Qwen3Model
```


아래 실험은 배치 크기 8로 실행되었습니다.

| 모델 | 모드 | 하드웨어 | 배치규모 | 대신/초 | GPU 메모리(VRAM) |
| ---------------- | ----------------- | --------------- | ---------- | ---------- | ----------------- |
| Qwen3모델 6억 | 교육 | 맥 미니 M4 CPU | 8 | 2 | - |
| Qwen3모델 6억 | 교육편성 | 맥 미니 M4 CPU | 8 | - | - |
| Qwen3모델 6억 | KV멕시 | 맥 미니 M4 CPU | 8 | 92 | - |
| Qwen3모델 6억 | KV젤리됨 | 맥 미니 M4 CPU | 8 | 128 | - |
|                  |                   |                 |            |            |                   |
| Qwen3모델 6억 | 교육 | 맥 미니 M4 GPU | 8 | 36 | - |
| Qwen3모델 6억 | 교육편성 | 맥 미니 M4 GPU | 8 | - | - |
| Qwen3모델 6억 | KV멕시 | 맥 미니 M4 GPU | 8 | 61 | - |
| Qwen3모델 6억 | KV젤리됨 | 맥 미니 M4 GPU | 8 | - | - |
|                  |                   |                 |            |            |                   |
| Qwen3모델 6억 | 교육 | 엔비디아 A100 GPU | 8 | 184 | 2.19GB |
| Qwen3모델 6억 | 교육편성 | 엔비디아 A100 GPU | 8 | 351 | 2.19GB |
| Qwen3모델 6억 | KV멕시 | 엔비디아 A100 GPU | 8 | 140 | 3.13GB |
| Qwen3모델 6억 | KV젤리됨 | 엔비디아 A100 GPU | 8 | 280 | 1.75GB |

