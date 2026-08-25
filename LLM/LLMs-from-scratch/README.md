# 대규모 언어 모델 구축(처음부터)

이 인터페이스에는 GPT와 아는 LLM을 개발, 사전 훈련 및 조정 코드가 포함되어 지원 책 [Build a Large Language Model (From Scratch)](https://amzn.to/4fqvn0D)의 공식적으로 코드입니다.

<br>
<br>

<a href="https://amzn.to/4fqvn0D"><img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/cover.jpg?123" width="250px"></a>

<br>

[*대규모 언어 모델 구축(처음부터)*](http://mng.bz/orYv)에서는 궁전 언어 모델(LLM)을 처음부터 계속해서 내부적으로 작동하는 방식을 확장할 수 있도록 해드릴 수 있습니다. 이 책에서는 특정 내용, 설명 및 예제를 통해 각 단계를 설명하면서 자신만의 LLM을 만드는 과정을 안내합니다.

교육 목적을 이루는 방식 기능을 모델을 훈련하고 하기 위해 이 책에서 설명하는 방법은 ChatGPT와 동일한 기본 모델을 만드는 데 사용되는 것을 설명합니다. 또한 이 책에는 조용함을 위해 더 큰 사전 훈련된 모델의 사용자를 로드하는 코드가 포함되어 있습니다.

- 공식 코드 소스](https://github.com/rasbt/LLMs-from-scratch) 링크
- [매닝(출판사 홈페이지) Book바로가기](http://mng.bz/orYv)
- [Amazon.com 책 페이지 링크](https://www.amazon.com/gp/product/1633437167)
- ISBN 9781633437166

<a href="http://mng.bz/orYv#reviews"><img src="https://sebastianraschka.com//images/LLMs-from-scratch-images/other/reviews.png" width="220px"></a>


<br>
<br>

이 부분의 섹션을 다운로드하려면 [ZIP 다운로드](https://github.com/rasbt/LLMs-from-scratch/archive/refs/heads/main.zip) 버튼을 클릭하거나 터미널에서 다음 복합을 실행하세요.

```bash
git clone --depth 1 https://github.com/rasbt/LLMs-from-scratch.git
```

<br>

(Manning 웹사이트에서 코드 번들을 다운로드한 경우 GitHub의 공식 코드 작성자([https://github.com/rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch))를 방문하여 최신 업데이트를 확인하세요.)

<br>
<br>


# 목차

이 `README.md` 파일은 Markdown(`.md`) 파일입니다. Manning 웹사이트에서 이 번들을 다운로드하고 컴퓨터에서 적절한 보기를 위해 Markdown 편집기나 미리 보기를 사용하는 것이 좋습니다. 아직 Markdown 편집기를 설치하지 마세요 [Ghostwriter](https://ghostwriter.kde.org)가 좋은 무료 옵션입니다.

또는 브라우저의 [https://github.com/rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)에서 GitHub의 이 파일과 다른 파일을 볼 수 있습니다. 마크다운이 자동으로 전송됩니다.

<br>
<br>


> **팁:**
> Python 및 Python 패키지 설치 및 코드 환경 설정에 대한 지침을 찾는 경우 [setup](setup) 빌드에 있는 [README.md](setup/README.md) 파일을 읽어야 합니다.

<br>
<br>

[![코드 테스트 Linux](https://github.com/rasbt/LLMs-from-scratch/actions/workflows/basic-tests-linux-uv.yml/badge.svg)](https://github.com/rasbt/LLMs-from-scratch/actions/workflows/basic-tests-linux-uv.yml)
[![코드 테스트 Windows](https://github.com/rasbt/LLMs-from-scratch/actions/workflows/basic-tests-windows-uv-pip.yml/badge.svg)](https://github.com/rasbt/LLMs-from-scratch/actions/workflows/basic-tests-windows-uv-pip.yml)
[![코드 테스트 macOS](https://github.com/rasbt/LLMs-from-scratch/actions/workflows/basic-tests-macos-uv.yml/badge.svg)](https://github.com/rasbt/LLMs-from-scratch/actions/workflows/basic-tests-macos-uv.yml)



| 장 제목 | 기본 코드(빠른 액세스용) | 모든 코드 + 보충 |
|------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------|-------------------------------|
| [설정 추천 사항](설정) <br/>[이 책을 가장 잘 쓰는 방법](https://sebastianraschka.com/blog/2025/reading-books.html) | - | - |
| 1장: 대규모 언어 모델 이해 | 코드 없음 | - |
| 2장: 문자데이터 작업 | - [ch02.ipynb](ch02/01_main-chapter-code/ch02.ipynb)<br/>- [dataloader.ipynb](ch02/01_main-chapter-code/dataloader.ipynb)(요약)<br/>- [exercise-solutions.ipynb](ch02/01_main-chapter-code/exercise-solutions.ipynb) | [./ch02](./ch02) |
| 3장: 주의사항 | - [ch03.ipynb](ch03/01_main-chapter-code/ch03.ipynb)<br/>- [multihead-attention.ipynb](ch03/01_main-chapter-code/multihead-attention.ipynb)(요약) <br/>- [운동 솔루션.ipynb](ch03/01_main-chapter-code/exercise-solutions.ipynb)| [./ch03](./ch03) |
| 4장: 처음부터 GPT형태 | - [ch04.ipynb](ch04/01_main-chapter-code/ch04.ipynb)<br/>- [gpt.py](ch04/01_main-chapter-code/gpt.py) (요약)<br/>- [exercise-solutions.ipynb](ch04/01_main-chapter-code/exercise-solutions.ipynb) | [./ch04](./ch04) |
| 5장: 유명인이 없는 데이터에 대한 사전 훈련 | - [ch05.ipynb](ch05/01_main-chapter-code/ch05.ipynb)<br/>- [gpt_train.py](ch05/01_main-chapter-code/gpt_train.py) (요약) <br/>- [gpt_generate.py](ch05/01_main-chapter-code/gpt_generate.py) (요약) <br/>- [exercise-solutions.ipynb](ch05/01_main-chapter-code/exercise-solutions.ipynb) | [./ch05](./ch05) |
| 6장: 문자를 보내어 응답합니다 | - [ch06.ipynb](ch06/01_main-chapter-code/ch06.ipynb) <br/>- [gpt_class_finetune.py](ch06/01_main-chapter-code/gpt_class_finetune.py) <br/>- [exercise-solutions.ipynb](ch06/01_main-chapter-code/exercise-solutions.ipynb) | [./ch06](./ch06) |
| Ch 7: 지침을 추가로 안내합니다. | - [ch07.ipynb](ch07/01_main-chapter-code/ch07.ipynb)<br/>- [gpt_instruction_finetuning.py](ch07/01_main-chapter-code/gpt_instruction_finetuning.py)(요약)<br/>- [ollama_evaluate.py](ch07/01_main-chapter-code/ollama_evaluate.py) (요약)<br/>- [exercise-solutions.ipynb](ch07/01_main-chapter-code/exercise-solutions.ipynb) | [./ch07](./ch07) |
| 부록 A: PyTorch 소개 | - [code-part1.ipynb](appendix-A/01_main-chapter-code/code-part1.ipynb)<br/>- [code-part2.ipynb](appendix-A/01_main-chapter-code/code-part2.ipynb)<br/>- [DDP-script.py](appendix-A/01_main-chapter-code/DDP-script.py)<br/>- [exercise-solutions.ipynb](appendix-A/01_main-chapter-code/exercise-solutions.ipynb) | [./appendix-A](./appendix-A) |
| 부록 B: 참고자료 및 추가 자료 | 코드 없음 | [./appendix-B](./appendix-B) |
| 부록 C: 운동 솔루션 | - [운동 솔루션 목록](부록-C) | [./appendix-C](./appendix-C) |
| 부록 D: 훈련 루프에 추가 기능 | - [appendix-D.ipynb](appendix-D/01_main-chapter-code/appendix-D.ipynb) | [./appendix-D](./appendix-D) |
| 부록 E: LoRA를 사용하여 소수의 효율적인 조정 | - [appendix-E.ipynb](appendix-E/01_main-chapter-code/appendix-E.ipynb) | [./appendix-E](./appendix-E) |

<br>
&nbsp;

아래의 멘탈 모델은 이 책에서 다루는 내용을 요약한 것입니다.

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/mental-model.jpg" width="650px">


<br>
&nbsp;

## 전제조건

가장 중요한 것은 Python 프로그래밍을 기반으로 하는 것입니다.
이러한 지식을 바탕으로 LLM의 매력적인 세계를 탐험할 준비가 잘 될 것입니다.
이 책에 제시된 개념과 코드 예제를 이해합니다.

관심 신경망에 대한 환경이 있는 경우 LLM이 해당 대상을 기반으로 구축할 특정 개념이 더 오래 활동할 수 있습니다.

이 책에서는 외부 LLM 라이브러리를 사용하지 않고 PyTorch를 사용하여 처음부터 코드를 구현합니다. PyTorch에 대한 자격이 있다면 더 많은 조건을 적용하는 PyTorch 기본 사항에 대해 약간의 부분이 확실히 유용합니다. PyTorch를 처음 사용하는 경우 부록 A에서 PyTorch에 대한 소개를 제공합니다. 또는 필수 사항을 학습하는 데 도움이 되는 책 [1시간 내부 PyTorch: 텐서에서 다중 GPU의 신경망 훈련까지](https://sebastianraschka.com/teaching/pytorch-1h/)을 찾아보실 수도 있습니다.



<br>
&nbsp;

## 하드웨어 요구 사항

이 책의 주요 장에 있는 코드는 특별한 기간 내에 노트북에서 실행하기 위해 특별한 하드웨어가 필요하지 않습니다. 이러한 접근 방식을 통해 광범위한 내부 활동에 참여할 수 있습니다. 또한 코드가 사용되는 경우 GPU를 자동으로 활용합니다. ( 추가 사항은 [설정](https://github.com/rasbt/LLMs-from-scratch/blob/main/setup/README.md) 문서를 참조하세요.)


&nbsp;
## 비디오 코스

[17시간 15분 가변 동영상 가변](https://www.manning.com/livevideo/master-and-build-large-lang-models) 여기 책의 각 장을 코딩합니다. 이 과정은 책의 구조를 구성하는 장과 섹션으로 구성되어 있어 책이나 보완적인 플레이어 코드에 대한 면 대안으로 사용할 수 있습니다.

<a href="https://www.manning.com/livevideo/master-and-build-large-언어-models"><img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/video-screenshot.webp?123" width="350px"></a>


&nbsp;


## 동반자 도서/속편

[*Build A Reasoning Model (From Scratch)*](https://mng.bz/lZ5B)는 면형 책이지만 *Build A Large Language Model (From Scratch)*의 속편으로 처리될 수 있습니다.

사전 훈련된 모델로 시작하여 추론 시간 확장, 강화 학습, 증류 등 다양한 추론 접근 방식을 구현하여 모델의 추론 기능을 향상시킵니다.

*대규모 건축 모델 구축(처음부터)*과 동일하게, [*추론 모델 구축(처음부터)*](https://mng.bz/lZ5B)에서는 이러한 방법을 처음부터 구현하는 방식으로 접근 방식을 취합니다.

<a href="https://mng.bz/lZ5B"><img src="https://sebastianraschka.com/images/reasoning-from-scratch-images/cover.webp?123" width="120px"></a>

- 아마존 링크(미정)
- [매닝링크](https://mng.bz/lZ5B)
- [GitHub 로그](https://github.com/rasbt/reasoning-from-scratch)

<br>

&nbsp;
## 연습

이 책의 각 장에는 여러 가지 연습 문제가 포함되어 있습니다. 솔루션은 부록 C에 수정되어 해당 코드 노트북은 이 글의 기본 장 폴더(예: [./ch02/01_main-chapter-code/exercise-solutions.ipynb](./ch02/01_main-chapter-code/exercise-solutions.ipynb))에서 사용할 수 있습니다.

코드 추가로 Manning 웹사이트에서 [대규모 언어 모델 구축에 대한 테스트(처음부터)](https://www.manning.com/books/test-yourself-on-build-a-large-lang-model-from-scratch)라는 제목의 170페이지 PDF를 무료로 다운로드할 수 있습니다. 각 장마다 약 30개의 퀴즈 질문과 솔루션이 포함되어 있어 이해도를 테스트하는 데 도움이 됩니다.

<a href="https://www.manning.com/books/test-yourself-on-build-a-large-언어-model-from-scratch"><img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/test-yourself-cover.jpg?123" width="150px"></a>

&nbsp;
## 보너스 자료

여러 폴더에는 관심 있는 독자를 위한 보너스로 선택 자료가 포함되어 있습니다.
- **설정**
- [Python 설정 팁](setup/01_ional-python-setup-preferences)
- [이 책에 사용된 Python 하우징 및 라이브러리 설치](setup/02_installing-python-libraries)
- [Docker 환경 설정 가이드](setup/03_ional-docker-environment)

- **2장: 텍스트 데이터 작업**
- [BPE(부활기) 처음부터](ch02/05_bpe-from-scratch/bpe-from-scratch-simple.ipynb)
- [다양한 BPE(인증서) 서명](ch02/02_bonus_bytepair-encoder)
- [임베딩 레이어와 면 레이어의 차이 이해](ch02/03_bonus_embedding-vs-matmul)
- [간단한 숫자를 사용하는 데이터로더 직관](ch02/04_bonus_dataloader-intuition)

- **3장: 코딩 주의 메커니즘**
- [효율적인 Multi-Head Attention 구현](ch03/02_bonus_efficient-multihead-attention/mha-implementations.ipynb)
- [PyTorch 복구 이해](ch03/03_understanding-buffers/understanding-buffers.ipynb)

- **4장: 처음부터 GPT 모델 구현**
- [FLOP 분석](ch04/02_performance-analytic/flops-analytic.ipynb)
- [KV 캐시](ch04/03_kv-cache)
- [주의 대안](ch04/#attention-alternatives)
- [그룹 쿼리 주의](ch04/04_gqa)
- [다중머리에 주의](ch04/05_mla)
- [슬라이딩 창주의](ch04/06_swa)
- [Gated DeltaNet](ch04/08_deltanet)
- [전문가 구성(MoE)](ch04/07_moe)

- **5장: 레이블이 지정되지 않은 데이터에 대한 사전 학습**
- [대체화물 추적작업](ch05/02_alternative_weight_loading/)
- [구텐베르그 프로젝트 데이터 세트에서 GPT 사전 훈련](ch05/03_bonus_pretraining_on_gutenberg)
- [훈련 루프에 부가 기능 추가](ch05/04_learning_rate_schedulers)
- [사전 훈련을 물리치는 하이퍼파라미터 최적화](ch05/05_bonus_hparam_tuning)
- [사전 훈련된 LLM과 다양한 설명하기 사용자 인터페이스 구축](ch05/06_user_interface)
- [GPT를 Llama로 변환](ch05/07_gpt_to_llama)
- [메모리 효율이 높은 프레임 로드](ch05/08_memory_efficient_weight_loading/memory-efficient-state-dict.ipynb)
- [새로운 내용으로 Tiktoken BPE 토크나이저 확장](ch05/09_extending-tokenizers/extend-tiktoken.ipynb)
- [더 빠른 LLM 교육을 제공하는 PyTorch 성능 팁](ch05/10_llm-training-speed)
- [LLM 실행](ch05/#llm-architectures-from-scratch)
- [Llama 3.2 처음부터](ch05/07_gpt_to_llama/standalone-llama32.ipynb)
- [Qwen3 처음부터 시작하고 전문가 구성(MoE)](ch05/11_qwen3/)
- [젬마3 처음부터](ch05/12_gemma3/)
- [올모 3 처음부터](ch05/13_olmo3/)
- [처음부터 작은 아야](ch05/15_tiny-aya/)
- [드롭인 교체로 다른 LLM을 사용하는 5장(예: Llama 3, Qwen 3)](ch05/14_ch05_with_other_llms/)
- **6장: 분류를 위한 미세 조정**
- [다양한 레이어를 유지하는 더 큰 모델을 사용하는 추가 실험](ch06/02_bonus_additional-experiments)
- [50,000개의 IMDb에 대한 분석 세트에서 다양한 어려움 설명](ch06/03_bonus_imdb-classification)
- [GPT 기반의 전투용 가로 기능 사용자 인터페이스 구축](ch06/04_user_interface)
- **7장: 지침을 따르도록 미세 조정**
- [가까운 찾기 항목 및 숫자 숫자 항목 생성을 데이터 세트 유틸리티](ch07/02_dataset-utilities)
- [OpenAI API 및 Ollama를 이용한 보안 보호 평가](ch07/03_model-evaluation)
- [입력받은 신호 조정을 위한 데이터 세트 생성](ch07/05_dataset- Generation/llama3-ollama.ipynb)
- [신호를 수신하여 데이터 세트 개선](ch07/05_dataset-Generation/reflection-gpt4.ipynb)
- [Llama 3.1 70B 및 Ollama를 사용하여 기본 설정 데이터 세트 생성](ch07/04_preference-tuning-with-dpo/create-preference-data-ollama.ipynb)
- [LLM → DPO(직접 기본 설정 최적화)](ch07/04_preference-tuning-with-dpo/dpo-from-scratch.ipynb)
- [ 신호가 조정된 GPT 탄성 복원력 사용자 인터페이스 구축](ch07/06_user_interface)

[처음부터라서](https://github.com/rasbt/reasoning-from-scratch) 미래의 추가 자료:

- **Qwen3(처음부터) 기본**
- [Qwen3 소스 코드 탐색 보기](https://github.com/rasbt/reasoning-from-scratch/blob/main/chC/01_main-chapter-code/chC_main.ipynb)
- [최적화된 Qwen3](https://github.com/rasbt/reasoning-from-scratch/tree/main/ch02/03_optimized-LLM)

- **평가**
- [검증자 기반 평가(MATH-500)](https://github.com/rasbt/reasoning-from-scratch/tree/main/ch03)
- [객관식 평가(MMLU)](https://github.com/rasbt/reasoning-from-scratch/blob/main/chF/02_mmlu)
- [LLM 리더보드 평가](https://github.com/rasbt/reasoning-from-scratch/blob/main/chF/03_leaderboards)
- [판사 작동 LLM 평가](https://github.com/rasbt/reasoning-from-scratch/blob/main/chF/04_llm-judge)
- **추론 확장**
- [자체 일관성](https://github.com/rasbt/reasoning-from-scratch/blob/main/ch04/01_main-chapter-code/ch04_main.ipynb)
- [자기 개선](https://github.com/rasbt/reasoning-from-scratch/blob/main/ch05/01_main-chapter-code/ch05_main.ipynb)

- **강화학습**(RL)
- [처음부터 GRPO를 사용하는 RLVR](https://github.com/rasbt/reasoning-from-scratch/blob/main/ch06/01_main-chapter-code/ch06_main.ipynb)


<br>
&nbsp;

## 질문, 피드백 및 이 저장소에 대한 기여


저는 모든 종류의 대화를 환영하며, [Manning.com/forum?product=raschka&page=1) 또는 [GitHub 토론](https://github.com/rasbt/LLMs-from-scratch/discussions)을 통해 공유하는 것이 가장 좋습니다. 마찬가지로, 질문이 있으면 다른 사람의 휴식을 방해하지 말고 지내세요.

이 저장소에는 인쇄된 책에 해당하는 코드가 포함되어 있기 때문에 실제 책과의 차이가 발생하므로 현재는 메인 챕터 코드의 내용을 확장하는 기여를 받아들일 수 없습니다. 일관성을 유지하면 모든 사람에게 원활한 경험을 제공하는 데 도움이 됩니다.


&nbsp;
## 인용

이 책이나 코드가 연구에 유용하다고 생각되면 인용해 보세요.

시카고 스타일 인용:

> 라슈카, 세바스찬. *대규모 건축 구축모델(처음부터)*. 매닝, 2024. ISBN: 978-1633437166.

BibTeX 항목:

```
@book{build-llms-from-scratch-book,
  author       = {Sebastian Raschka},
  title        = {Build A Large Language Model (From Scratch)},
  publisher    = {Manning},
  year         = {2024},
  isbn         = {978-1633437166},
  url          = {https://www.manning.com/books/build-a-large-language-model-from-scratch},
  github       = {https://github.com/rasbt/LLMs-from-scratch}
}
```
