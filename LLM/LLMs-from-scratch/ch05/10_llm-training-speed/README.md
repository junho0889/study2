# 더 빠른 LLM 교육을 제공하는 PyTorch 성능 팁



이 책은 교육 목적으로 작성되었습니다. 즉, 원래 코드는 계속 유지됩니다. 여기에는 CPU 및 GPU를 포함하는 다양한 하드웨어가 포함되어 있습니다. 그러나 LLM 교육 기능은 더욱 향상되어 몇 가지 독특한 PyTorch 및 GPU 기능을 사용할 수도 있습니다.

이 폴더에는 LLM의 성능 최적화와 5장에 소개된 훈련 서비스를 보여주는 세밀한 파일 코드가 포함되어 있습니다.

1. [`00_orig.py`](00_orig.py): CPU 및 단일 GPU 훈련을 원본 5장 코드입니다.
➤ 실행 방법: `python 00_orig.py`

2. [`01_opt_single_gpu.py`](01_opt_single_gpu.py): 단일 GPU 분석에 최적화된 버전입니다.
➤ 실행 방법: `python 01_opt_single_gpu.py`

3. [`02_opt_multi_gpu_ddp.py`](02_opt_multi_gpu_ddp.py): DDP(분산 데이터 축소)를 통해 다중 GPU 분석을 최적화한 버전입니다.
➤ 실행 방법: `torchrun --nproc_per_node=4 02_opt_multi_gpu_ddp.py`
(**참고:** `01_opt_single_gpu.py`에 비해 변경 사항을 변경하기 위해 이 확장이 가능하므로 `torchrun`을 사용할 수 있는 다중 처리를 지원합니다. 다중 GPU 지원이 `python 02_opt_multi_gpu_ddp.py`을 포함하지 않는 의미를 공유합니다**)

**이러한 수정으로 인해 훈련 ​​속도는 12,525개 포함(단일 A100)에서 142,156개 포함(단일 A100)하고 419,259개(4x A100)으로 처리됩니다.**

나중에 더 많은 범위를 구분하여 확장할 계획입니다. 현재 코드에 추가된 개선 사항을 확인하는 가장 쉬운 방법은 Visual Studio Code에서 파일을 표시하는 "선택 항목 비교" 기능을 통해 차이점을 살펴보는 것입니다.

![VS 비교](https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/llm-training-speed/vs-code-compare.png)

![PyTorch 팁](https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/pytorch-tips/pytorch-tips.webp?1)


&nbsp;
## 단일 GPU 속도 비교

위에서 언급한 것처럼 설명할 계획입니다. 현재 이 섹션에는 각 부분에 대한 의미/초 옆에 기능 기능 개요가 포함되어 있습니다. 모든 실험은 A100 GPU에서 실행되었습니다.

&nbsp;
### 기준선

`00_orig.py` 서버는 기준으로 중요한 중요한 사항에 대해 다음 레스토랑 5장을 사용합니다.

- 확장 길이가 4배 더 적합합니다(이것은 5장에 비해 `00_orig.py`의 상대적으로 큰 메모리 공간을 설명합니다).
- 4배의 배치 크기 변경(`00_orig.py`의 상대적으로 큰 메모리 공간의 또 다른 이유)
- 학습 데이터 크기를 늘리기 위한 더 큰 공개 도메인 도서.

하이퍼파라미터는 헬리콥터를 생각하고 과적합을 줄이는 데 어리석은 최적화가 LLM이 아니라 마지막에 생성하는 부분이 어리버리하지 않을 수 있습니다. 그러나 주요 내용은 여기에서 속도를 참조하는 역할을 하는 `tok/sec` 측정 항목에 중요하지 않습니다(높을 관계 관계).

```bash
ubuntu@159-13-52-60:~$ python 00_orig.py
PyTorch version: 2.6.0+cu124
Using cuda
CUDA version: 12.4

Ep 1, Step 000000, Train: 9.535, Val: 9.609, Step tok/sec: 7238, Avg tok/sec: 0
Ep 1, Step 000015, Train: 6.201, Val: 6.152, Step tok/sec: 12545, Avg tok/sec: 12545
Ep 1, Step 000030, Train: 5.663, Val: 5.688, Step tok/sec: 12490, Avg tok/sec: 12517
Ep 1, Step 000045, Train: 5.316, Val: 5.362, Step tok/sec: 12541, Avg tok/sec: 12525
Every effort moves you, and's, and I am not be a

...

Ep 15, Step 000735, Train: 0.227, Val: 6.818, Step tok/sec: 11599, Avg tok/sec: 12248
Ep 15, Step 000750, Train: 0.300, Val: 6.895, Step tok/sec: 12530, Avg tok/sec: 12253
Ep 15, Step 000765, Train: 0.150, Val: 6.914, Step tok/sec: 12532, Avg tok/sec: 12259
Every effort moves you like best to think which he held in the room in him, the interest was the night, the realities of the affairs Bulstrode's duty, now!' the fact is another man, conquests

Allocated memory: 2.5069 GB
Reserved memory: 26.2617 GB
```

`01_opt_single_gpu.py`에는 아래에 있는 모든 변경 사항이 포함되어 있습니다.

비교는 항상 이전 섹션의 첫 번째 에포크 이후 평균 토크/초와 할당된 메모리를 기반으로 합니다.

&nbsp;
### 1. 즉석에서 인과관계 마스크 만들기

- 인과 마스크를 저장하는 대신 즉석에서 인과 마스크를 생성하여 메모리 포트를 줄입니다(여기서는 131k 입력 의미를 지원하는 Llama 3.2와 일치하는 긴 확장 크기 모델에서 합산할 수 있습니다).

전에:
- `Avg tok/sec: 12525`
- `Reserved memory: 26.2617 GB`

후에:
- `Avg tok/sec: 12526`
- `Reserved memory: 26.2422 GB`

&nbsp;
### 2. 텐서 코어 사용

- 텐서 코어 사용(A100 이상과 동일 Ampere GPU에서만 작동)

전에:
- `Avg tok/sec: 12526`
- `Reserved memory: 26.2422 GB`

후에:
- `Avg tok/sec: 27648`
- `Reserved memory: 26.2422 GB`

&nbsp;
### 3. AdamW 최적화 프로그램을 건너뛰었습니다.

- `fused=True`을(를) 설정하여 `AdamW`에 대한 건너뛰기를 사용합니다.

전에:
- `Avg tok/sec: 27648`
- `Reserved memory: 26.2422 GB`

후에:
- `Avg tok/sec: 28399`
- `Reserved memory: 26.2422 GB`

&nbsp;
### 4. 데이터 로더에 고정된 메모리

- 데이터 로더에서 `pin_memory=True`을 사용하여 GPU 메모리를 사전에 작성하고 재개합니다.

전에:
- `Avg tok/sec: 28399`
- `Reserved memory: 26.2422 GB`

후에:
- `Avg tok/sec: 28402`
- `Reserved memory: 26.2422 GB`

&nbsp;
### 5. bfloat16 주로 사용

- 32비트 비트에서 16비트 브레인 부분(bfloat16) 범위로 전환합니다(이 주제에 대한 자세한 내용은 내 [여기 기사](https://magazine.sebastianraschka.com/p/the-missing-bits-llama-2-weights)를 참조하세요).

전에:
- `Avg tok/sec: 28402`
- `Reserved memory: 26.2422 GB`

후에:
- `Avg tok/sec: 45486`
- `Reserved memory: 13.7871 GB`

&nbsp;
### 6. 처음부터 코드를 PyTorch 클래스로 교체

- LayerNorm 및 GeLU의 처음부터 구현을 PyTorch의 기본 구현으로 대체합니다.

전에:
- `Avg tok/sec: 45486`
- `Reserved memory: 13.7871 GB`

후에:
- `Avg tok/sec: 55256`
- `Reserved memory: 11.5645 GB`

&nbsp;
### 7. FlashAttention 사용하기

- 처음부터 멀티 헤드 어텐션 구현 대신 FlashAttention과 함께 PyTorch의 자체 어텐션 기능을 사용합니다.


전에:
- `Avg tok/sec: 55256`
- `Reserved memory: 11.5645 GB`

후에:
- `Avg tok/sec: 91901`
- `Reserved memory: 5.9004 GB`

&nbsp;
### 8. `pytorch.compile` 사용하기

- `torch.compile(model)`을(를) 사용합니다. 속도를 유지하기 위해서는 첫 번째 반복이 유지됩니다. `Avg tok/sec` 측정에는 평균 무게의 첫 번째 단계만 포함되므로 이제 1회에 포크 `Step tok/sec`을 사용합니다.


전에:
- `Avg tok/sec: 91901`
- `Reserved memory: 5.9004 GB`

후에:
- `Step tok/sec: 112046`
- `Reserved memory: 6.1875 GB`

<br>

---

**윈도우 노트**

- Windows에서는 서리가 까다로울 수 있습니다.
- `torch.compile()`은 리어를 JIT 리어하고 작동하는 C/C++ 툴체인이 필요한 인덕터를 사용합니다.
- CUDA의 경우 Inductor는 커뮤니티 패키지 `triton-windows`을 통해 사용 가능 Triton에도 의존합니다.
- `cl not found`이 표시되면 ["C++rod"를 사용하여 Visual Studio Build Tools 설치](https://learn.microsoft.com/en-us/cpp/build/vscpp-step-0-installation?view=msvc-170)하고 "x64 기본 도구"를 Python에서 실행합니다.
- CUDA에 `triton not found`이표시되어 `triton-windows`을 설치합니다(예: `uv pip install "triton-windows<3.4"`).
- CPU가 있는 경우가 있습니다. [Windows용 PyTorch 인덕터 가이드](https://docs.pytorch.org/tutorials/unstable/inductor_windows.html)를 반대하는 것이 아닙니다.
- 여기서는 UTF-8 오류를 방지하려면 Visual Studio 2022 설치 시 한국어 버전을 설치하는 것이 중요합니다.
- 또한 노트북이 아니라 "Visual Studio 2022 개발자로서"를 통해 코드를 실행해야 하는 경우 참고하세요.
- 이 설정이 까다롭다면 컴파일을 건너뛸 수 있습니다. **컴파일은 선택 사항이며 모든 코드 예제는 컴파일 없이도 잘 작동합니다**

---

&nbsp;
### 9. 어휘 패딩

- Here, we slightly increase the vocabulary size from 50,257 to 50,304, which is the nearest multiple of 64. This tip was suggested to me by my former colleague Carlos Mocholi, who mentioned that it originally came from Andrej Karpathy (likely from [this post](https://x.com/karpathy/status/1621578354024677377)). Karpathy's recommendation is based on an interaction with the PyTorch team, who gave advice on `torch.compile` as mentioned by [Bertrand Maher](https://www.linkedin.com/feed/update/urn:li:activity:7309569006057795584?commentUrn=urn%3Ali%3Acomment%3A%28activity%3A7309569006057795584%2C7309754284185669632%29&dashCommentUrn=urn%3Ali%3Afsd_comment%3A%287309754284185669632%2Curn%3Ali%3Aactivity%3A7309569006057795584%29). A good resource for this are [NVIDIA's guidelines on tensor shapes](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html#tensor-core-shape), where batch sizes and linear layer dimensions are commonly chosen as multiples of certain values. Furthermore, the vocab-padding trick was described by NVIDIA's Megatron team a long time ago (see the 2019 [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053) paper).

전에:
- `Step tok/sec: 112046`
- `Reserved memory: 6.1875 GB`

후에:
- `Step tok/sec: 127345`
- `Reserved memory: 5.8906 GB`

&nbsp;
### 10. 배치 크기 늘리기

- 마지막으로 배치 크기를 GPU로 지원하여 최대 2개의 크기 크기입니다.

전에:
- `Step tok/sec: 127345`
- `Reserved memory: 5.8906 GB`

후에:
- `Step tok/sec: 142156`
- `Reserved memory: 22.5078 GB`


&nbsp;
## GPU 속도 비교

현재 우리는 1개가 아닌 4개의 GPU를 사용하기 때문에 완전한 공정한 처리가 가능하지만, 몇 가지 GPU 메모리로 인해 훈련이 병목 현상을 사용하지 않는 경우에는 사용할 수 없는 가장 빠른 다중 GPU 기술 변환 데이터 변환을 사용하면 눈에 힘을 주는 속도를 향상시킬 수 있습니다.

이전(단일 GPU):
- `Step tok/sec: 142156`
- `Reserved memory: 22.5078 GB`

이후(4 GPU):
- `Step tok/sec: 419259`
- `Reserved memory: 22.7969 GB`
