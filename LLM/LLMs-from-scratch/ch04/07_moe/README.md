# 전문가 구성(MoE)

이 자료는 일반 피드포워드(FFN) 레이어 대신 MoE(Mixture-of-Experts) 레이어를 사용할 때 메모리 메모리(토큰당)를 보여줍니다.



&nbsp;
## 소개

MoE의 최신 기술은 신호 블록의 피드포워드를 가장 전문적인 부분으로 교체하는 것입니다. 여기 전문가 레이어는 피드포워드 모듈입니다. 이 아래 그림과 부분의 단일 포워드 블록은 사랑하는 사람으로 대체된다는 의미입니다.



&nbsp;

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/moe-memory/1.webp" alt="SWA" width="800px" />

변형 블록 내부의 연결 블록(위 그림에서 어두운 회색 블록으로 표시)에는 일반적으로 모델의 전체 종류가 많이 포함되어 있습니다. (변환기 블록과 일치하는 피드포워드 블록은 LLM에서 여러 번 반복됩니다. DeepSeek-V3의 경우 61번입니다.)

따라서 *단일* 피드포워드 블록을 *다중* 피드포 큰 블록 블록(MoE 설정에서 실행되는 것과 같이)으로 대체하면 모델의 전체 줄기를 쪼개는 것입니다. 모든 전문가에 대해 모든 전문가를 사용("활성화")하지 않는 것입니다. 대신 라우터는 소수당 전문가 하위 집합만 선택합니다.

한 번에 소수의 전문가만 활동하기 MoE 모듈은 활동 전체에 대해 개별적으로 설정하는 *밀도* 모듈과 달리 *희소*라고 하는 경우가 많은 경우입니다. 그러나 MoE를 추가로 분리하기 때문에 LLM의 작은 부분이 너무 많아서 훈련할 수 있는 것보다 더 많은 지식을 가지고 있을 수 있습니다. 그러나 희소성은 모든 종류의 분리를 함께 사용하지 않기 때문에 보호를 유지합니다.

예를 들어 DeepSeek-V3에는 MoE 모듈당 256명의 전문가가 있고 총 6,710억 특수 항목이 있습니다. 그러나 제한 사항은 한 번에 9명의 전문 전문가 전문가만 활성화됩니다(공유 전문가 1명 + 라우터에 의해 선택된 8명). 이것이 전체 6,710억의 방향으로 향하는 방향에 370억이 개별적으로 사용되는 의미입니다.

DeepSeek-V3 MoE 설계자의 특별한 특징 중 하나는 공유 전문가를 사용한다는 것입니다. 모든 것에 대해 소통하고 있는 전문가입니다. 이 아이디어는 새로운 것이 이미 [2022 DeepSpeed-MoE](https://arxiv.org/abs/2201.05596) 및 [2024 DeepSeek MoE](https://arxiv.org/abs/2401.06066)에 소개되었습니다.

&nbsp;

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/moe-memory/3.webp?1" alt="MoE shared expert" width="500px" />

([DeepSeekMoE: 전문 맞춤 언어 모델의 전문가 전문화를 향하여](https://arxiv.org/abs/2401.06066)

&nbsp;

전문가를 공유하면 얻을 수 있는 이점은 [DeepSpeed-MoE 안쪽](https://arxiv.org/abs/2201.05596)에서 처음으로 언급된 편집입니다. 여기 전문가는 그렇지 않은 경우에 비해 빛나 보이는 성능이 완전히 사실임을 발견했습니다. 이 섹션은 반복되는 패턴을 더욱 개별적으로 전문가가 학습할 필요가 있기 때문에 더 전문적인 패턴을 배울 수 있는 부분이 더 멋진 작업이 될 수 있다는 것입니다.

&nbsp;
## 전문가 전문가(MoE)

MoE 모델의 메모리 스토리지는 주로 스토리지와 컴퓨팅이 활성화되는 것입니다. 일반(밀도) FFN(피드포워드 부분)에서는 모든 의미가 전체 소형으로 활성화됩니다.

MoE 섹션은 소수당 전문가 하위 인사(예: `num_experts` 중 `top_k`)를 받아들일 수 있는 권한을 부여합니다.

MoE 섹션을 사용하는 경우에는 제외당 `top_k` 전문가만 활성화할 수 있는 메모리라면(및 컴퓨팅)은 동일한 총합의 조밀한 FFN에 비해 `top_k / num_experts` 인수로 확장됩니다.


이 폴더의 [memory_estimator_moe.py](memory_estimator_moe.py)는 시트를 다양한 구성에 사용할 수 있도록 적용하여 FFN을 제거서 MoE를 사용하여 공유할 수 있는 메모리 양을 사용할 수 있습니다(이것은 단일 변환기 블록에 대한 총을 가져오기 위해 모델의 변환기 블록을 끌어낼 수 있습니다).

```bash
uv run memory_estimator_moe.py --emb_dim 7168 --hidden_dim 14336 --ffn_type swiglu \
  --num_experts 8 --top_k 2 --match_dense 
==== Config ====
emb_dim                : 7168
hidden_size            : 14336
ffn_type               : swiglu
num_experts            : 8
top_k                  : 2
dtype                  : bf16 (2 Bytes/elem)
match_dense            : True

==== Model weights (parameters) ====
Dense FFN params       : 308,281,344 (0.62 GB)
Per-expert params      : 38,535,168 (0.08 GB)
Router params          : 57,344 (0.00 GB)
MoE TOTAL params       : 308,338,688 (0.62 GB)
MoE ACTIVE/Token       : 77,127,680 (0.15 GB)
moe_hidden_size        : 1792
```

따라서 위 결과를 바탕으로 입력/출력 넓은이(`emb_dim`)가 7,168이고 기본(`hidden_dim`)가 14,336인 FFN이 있는 경우 이 부분에 ~308M 소형 가변가 및 이러한 모든 가변형이 순방향 전달 크기에서 활성화된다는 것을 알 수 있습니다.

이제 대략적인 등급 수의 총 부분별(~308M)을 특별 MoE 부분을 사용하고 전문가 2명의 전문가가 있는 경우 각 정방향 패스에서 ~77M 부분별 활성화됩니다.

또한, 전문가 수가 일정하고 전문가가 많을수록 활성 매개변수의 수가 줄어들고 "절감"이 커집니다.

&nbsp;

&nbsp;

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/moe-memory/2.webp" alt="SWA" width="500px" />



&nbsp;

다음을 통해 이 플롯을 재현할 수 있습니다.

```bash
uv run plot_memory_estimates_moe.py \
    --emb_dim 7168 \
    --hidden_dim 28672 \
    --ffn_type swiglu \
    --top_k 8
```


&nbsp;
## MoE 코드 예

이 폴더의 [gpt_with_kv_ffn.py](gpt_with_kv_ffn.py) 및 [gpt_with_kv_moe.py](gpt_with_kv_moe.py) 파일은 GPT 모델 구현체에서 일반 FFN 및 MoE 메모리 기능을 지원합니다. 두 개의 펼쳐져 있는 페이지 모두 이 페이지의 첫 번째 그림에 그렇게 [SwiGLU](https://arxiv.org/abs/2002.05202) 피드포워드 모듈을 사용합니다(GPT-2는 전통적으로 GELU를 사용함).

**참고: 훈련을 받지 않은 경우에는 생성하지 마십시오. 훈련된 MoE는 [../../ch05/11_qwen3/standalone-qwen3-moe-plus-kvcache.ipynb](../../ch05/11_qwen3/standalone-qwen3-moe-plus-kvcache.ipynb)의 의심스러운 자료에서 찾을 수 있습니다.**



먼저 일반 FFN을 사용하여 모델을 실행해 보세요.


```bash
uv run gpt_with_kv_ffn.py \
--max_new_tokens 1024 \
--n_heads 16 \
--n_layers 12 \
--emb_dim 4096 \
--hidden_dim 32768

...
Avg FFN time/call: 0.759 ms
Avg FFN mem delta/call: 0.19 MB (max 0.75 MB)
...
Time: 25.13 sec
40 tokens/sec
Max memory allocated: 11.47 GB
```

MoE는 서로 협력하여 전문가 그룹을 필요로 합니다. 예를 들어 32명의 전문가를 사용하려면 `--hidden_dim 32768/32`을 설정해야 합니다.


```bash
uv run gpt_with_kv_moe.py \
--max_new_tokens 1024 \
--n_heads 16 \
--n_layers 12 \
--emb_dim 4096 \
--hidden_dim 1024 \
--num_experts 32 \
--num_experts_per_tok 2

...
Avg MoE FF time/call: 1.555 ms
Avg MoE FF mem delta/call: 0.04 MB (max 0.11 MB)
...
Time: 35.11 sec
29 tokens/sec
Max memory allocated: 11.48 GB
```

조밀한 피드포워드 섹션이 약 0.76ms 내부에 처리되는 대략 0.19MB의 활성화를 사용하는 것을 볼 수 있습니다(최대 0.75MB).

희소 MoE 레이어는 약 0.04MB의 메모리만 유지합니다(최고 0.11MB). 그러나 컴퓨팅 시간의 약 2배의 비용이 적용됩니다. (라우드 방식의 헤드가 추가 가능하도록 구현될 가능성이 가장 높습니다.)

두 버전은 모두 클래스의 개별 부분을 로드하고 여기에서 지배적인 등급 KV 캐시 크기를 공유하기 때문에 전체 읽기는 두 가지 경우 모두 약 11.5GB의 GPU 메모리로 유지됩니다.

어느 쪽이든 MoE가 FFN 메모리 약 4~5배의 공간으로 내장된 컴퓨팅 시간을 2배로 배치할 수 있는 충전 지점을 볼 수 있습니다.

예를 들어 배치 크기가 1보다 큰 경우(여기서는 코드 단순성으로 인해 배치가 없음) 한 번에 더 많은 토큰을 처리하면 절감 효과가 더욱 뚜렷해집니다.



