# `llms-from-scratch` PyPI 패키지

이 유틸리티는 PyPI 패키지를 사용하면 *처음부터 궁전 언어 모델을 구축* 책의 다양한 장 코드를 쉽게 사용할 수 있습니다.

&nbsp;
## 설치

&nbsp;
### PyPI에서

공식 [Python 패키지 색상](https://pypi.org/project/llms-from-scratch/)(PyPI)에서 `llms-from-scratch` 패키지를 설치합니다.

```bash
pip install llms-from-scratch
```

> **참고:** [`uv`](https://github.com/astral-sh/uv)를 사용하는 경우 `pip`을 `uv pip`으로 받거나 `uv add`을 사용하세요.

```bash
uv add llms-from-scratch
```



&nbsp;
### GitHub에 편집 기능이 포함되어 있습니다

코드를 수정하고 개발 중에 해당 변경 사항을 반영하려면 다음을 수행하세요.

```bash
git clone https://github.com/rasbt/LLMs-from-scratch.git
cd LLMs-from-scratch
pip install -e .
```

> **참고:** `uv`에는 다음을 사용하시기 바랍니다.

```bash
uv add --editable . --dev
```



&nbsp;
## 패키지 사용하기

설치한 후에는 다음을 사용하여 모든 챕터에서 코드를 가져올 수 있습니다.

```python
from llms_from_scratch.ch02 import GPTDatasetV1, create_dataloader_v1

from llms_from_scratch.ch03 import (
    SelfAttention_v1,
    SelfAttention_v2,
    CausalAttention,
    MultiHeadAttentionWrapper,
    MultiHeadAttention,
    PyTorchMultiHeadAttention # Bonus: Faster variant using PyTorch's scaled_dot_product_attention
)

from llms_from_scratch.ch04 import (
    LayerNorm,
    GELU,
    FeedForward,
    TransformerBlock,
    GPTModel,
    GPTModelFast # Bonus: Faster variant using PyTorch's scaled_dot_product_attention
    generate_text_simple
)

from llms_from_scratch.ch05 import (
    generate,
    train_model_simple,
    evaluate_model,
    generate_and_print_sample,
    assign,
    load_weights_into_gpt,
    text_to_token_ids,
    token_ids_to_text,
    calc_loss_batch,
    calc_loss_loader,
    plot_losses,
    download_and_load_gpt2
)

from llms_from_scratch.ch06 import (
    download_and_unzip_spam_data,
    create_balanced_dataset,
    random_split,
    SpamDataset,
    calc_accuracy_loader,
    evaluate_model,
    train_classifier_simple,
    plot_values,
    classify_review
)

from llms_from_scratch.ch07 import (
    download_and_load_file,
    format_input,
    InstructionDataset,
    custom_collate_fn,
    check_if_running,
    query_model,
    generate_model_scores
)

	
from llms_from_scratch.appendix_a import NeuralNetwork, ToyDataset

from llms_from_scratch.appendix_d import find_highest_gradient, train_model
```



&nbsp;

### GPT-2 KV 변형(보너스 자료)

```python
from llms_from_scratch.kv_cache.gpt2 import GPTModel
from llms_from_scratch.kv_cache.generate import generate_text_simple
```

KV 캐시에 대한 내용은 [KV 캐시 README](../../ch04/03_kv-cache)를 참조하세요.



&nbsp;

### 라마 3(보너스 자료)

```python
from llms_from_scratch.llama3 import (
		load_weights_into_llama,
  	Llama3Model,
    Llama3ModelFast,
    Llama3Tokenizer,
    ChatFormat,
    clean_text
)

# KV cache drop-in replacements
from llms_from_scratch.kv_cache.llama3 import Llama3Model
from llms_from_scratch.kv_cache.generate import generate_text_simple
```

`llms_from_scratch.llama3` 사용 정보는 [본 섹션](../../ch05/07_gpt_to_llama/README.md)을 참조하세요.

KV 캐시에 대한 내용은 [KV 캐시 README](../../ch04/03_kv-cache)를 참조하세요.


&nbsp;
### Qwen3(보너스 자료)

```python
from llms_from_scratch.qwen3 import (
    load_weights_into_qwen,
    Qwen3Model,
    Qwen3Tokenizer,
)

# KV cache drop-in replacements
from llms_from_scratch.kv_cache.qwen3 import Qwen3Model
from llms_from_scratch.kv_cache.generate import (
    generate_text_simple,
    generate_text_simple_stream
)

# KV cache drop-in replacements with batched inference support
from llms_from_scratch.kv_cache_batched.generate import (
    generate_text_simple,
    generate_text_simple_stream
)
from llms_from_scratch.kv_cache_batched.qwen3 import Qwen3Model
```

`llms_from_scratch.qwen3` 사용 정보는 [이 섹션](../../ch05/11_qwen3/README.md)을 참조하세요.

KV 캐시에 대한 내용은 [KV 캐시 README](../../ch04/03_kv-cache)를 참조하세요.
