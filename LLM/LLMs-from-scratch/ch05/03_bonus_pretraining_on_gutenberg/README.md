# 프로젝트 구텐베르그 데이터세트에서 GPT 사전 훈련

이 라이브러리의 코드에는 Project Gutenberg가 제공하는 무료 도서를 기반으로 소형 GPT 모델을 훈련하기 위한 코드가 포함되어 있습니다.

Project Gutenberg 웹사이트에 등록되어 있습니다. "Project Gutenberg eBook의 대부분은 미국의 표시에 있습니다."

프로젝트 구텐 베르그에서 제공하는 권한 사용에 대한 자세한 내용은 [구텐 베르그 권한, 권한 및 기타 일반 요청](https://www.gutenberg.org/policy/permission.html) 페이지를 읽어야 합니다.

&nbsp;
## 이 코드를 사용하는 방법

&nbsp;

### 1) 데이터 세트 다운로드

이 섹션에서는 [`pgcorpus/gutenberg`](https://github.com/pgcorpus/gutenberg) GitHub의 코드를 사용하여 Project Gutenberg에서 책을 다운로드합니다.

이 글을 보는 시점에서 이 약 50GB의 디스크 공간이 필요하고 약 10~15시간이 소요될 수 있습니다 그 이후로 프로젝트 구텐 버그가 얼마나 성장할 수 있는지에 따라 더 많은 속도를 추가할 수 있습니다.

&nbsp;
#### Linux 및 macOS 사용자를 위한 다운로드 지침


Linux 및 macOS 사용자는 다음 단계에 따라 데이터 세트를 다운로드할 수 있습니다(Windows 사용자의 경우 참고 사항을 참조하세요).

1. @@C0@더를 작업으로 설정하여 `gutenberg`펼쳐폴을 이 폴더에 복제합니다(제공됨 `prepare_dataset.py` 및 `pretraining_simple.py`펼쳐 실행하는 데 필요합니다). 예를 들어 `LLMs-from-scratch` 외부 폴더에 있는 경우 다음을 통해 *03_bonus_pretraining_on_gutenberg* 폴더로 이동합니다.
```bash
cd ch05/03_bonus_pretraining_on_gutenberg
```

2. 추가에 `gutenberg` 복제합니다.
```bash
git clone https://github.com/pgcorpus/gutenberg.git
```

3. 장소로 복제된 `gutenberg` 폴더의 폴더로 이동합니다.
```bash
cd gutenberg
```

4. `gutenberg` 대상자의 *requirements.txt*에 정의되어 있는 패키지를 설치합니다.
```bash
pip install -r requirements.txt
```

5. 데이터를 다운로드합니다:
```bash
python get_data.py
```

6. `03_bonus_pretraining_on_gutenberg` 폴더로 다시 이동합니다.
```bash
cd ..
```

&nbsp;
#### Windows 사용자를 위한 특별 지침

[`pgcorpus/gutenberg`](https://github.com/pgcorpus/gutenberg) 코드는 Linux 및 macOS와 모두 호환됩니다. 그러나 Windows 사용자는 `subprocess`추형에 `shell=True`을 추가하고 `rsync`을 대신하여 조정해야 합니다.

또는 Windows에서 실행하는 것이 더 쉬운 방법은 사용자가 Windows에서 Ubuntu를 사용하여 Linux 환경을 검색할 수 있도록 하는 "Linux용 Windows 하위 시스템"(WSL) 기능을 사용하는 것입니다. 자세한 내용은 [Microsoft 공식 가이드 가이드](https://learn.microsoft.com/en-us/windows/wsl/install) 및 [튜토리얼](https://learn.microsoft.com/en-us/training/modules/wsl-introduction/)을 참조하세요.

WSL을 사용하는 경우 Python 3이 설치되어 있는지 확인하고(`python3 --version`을 통해 확인하거나 Python 3.10의 경우 `sudo apt-get install -y python3.10`을 사용 설치) 에 다음을 설치하도록 설치하십시오.

```bash
sudo apt-get update && \
sudo apt-get upgrade -y && \
sudo apt-get install -y python3-pip && \
sudo apt-get install -y python-is-python3 && \
sudo apt-get install -y rsync
```

> **참고:**
> Python 설정 및 패키지 설치 방법에 대한 지침은 [선택적 Python 설정 기본 설정](../../setup/01_ional-python-setup-preferences/README.md) 및 [Python 추가 설치](../../setup/02_installing-python-libraries/README.md)에서 제공할 수 있습니다.
>
> 선택적으로 Ubuntu를 실행하는 Docker 이미지가 이 리포지토리와 함께 제공됩니다. Docker로 컨테이너 이미지를 실행하는 방법에 대한 지침은 [선택적 Docker 환경](../../setup/03_ional-docker-environment/README.md)에서 처리할 수 있습니다.

&nbsp;
### 2) 데이터 세트 준비

다음으로 `prepare_dataset.py`펼쳐보세요. 이 글은 (이 글을 사용하는 부분에서 60,173개) 텍스트 파일을 더 자세히 이해할 수 있는 큰 파일로 연결하여 펼쳐져 있는 위치에서 전송하고 액세스할 수 있도록 합니다.

```bash
python prepare_dataset.py \
  --data_dir gutenberg/data/raw \
  --max_size_mb 500 \
  --output_dir gutenberg_preprocessed
```

```
...
Skipping gutenberg/data/raw/PG29836_raw.txt as it does not contain primarily English text.                                     Skipping gutenberg/data/raw/PG16527_raw.txt as it does not contain primarily English text.                                     100%|██████████████████████████████████████████████████████████| 57250/57250 [25:04<00:00, 38.05it/s]
42 file(s) saved in /Users/sebastian/Developer/LLMs-from-scratch/ch05/03_bonus_pretraining_on_gutenberg/gutenberg_preprocessed
```


> **팁:**
> 생성된 파일은 일반 텍스트 형식으로 저장되며 단순성을 위해 사전 토큰화되지 않습니다. 그러나 데이터 세트를 더 자주 사용하거나 여러 에포크에 대해 훈련하려는 경우 계산 시간을 절약하기 위해 데이터 세트를 사전 토큰화된 형식으로 저장하도록 코드를 업데이트할 수 있습니다. 자세한 내용은 이 페이지 하단의 *디자인 결정 및 개선 사항*을 참조하세요.

> **팁:**
> 더 작은 파일 크기(예: 50MB)를 선택할 수 있습니다. 따라서 더 많은 파일이 생성되는 테스트 목적으로 소수의 파일에 대해 더 빠른 사전 학습을 실행하는 데유능할 수 있습니다.


&nbsp;
### 3) 사전 학습 스크립트 실행

다음과 같이 사전 학습 스크립트를 실행할 수 있습니다. 추가 명령줄 인수는 설명을 위해 기본값과 함께 표시됩니다.

```bash
python pretraining_simple.py \
  --data_dir "gutenberg_preprocessed" \
  --n_epochs 1 \
  --batch_size 4 \
  --output_dir model_checkpoints
```

출력은 다음과 같은 형식으로 지정됩니다.

> 총 파일 수: 3
> 바이트화 파일 1/3: data_small/combined_1.txt
> 훈련 ...
> Ep 1(Step 0): Train loss 9.694, Val loss 9.724
> Ep 1(100단계): Train loss 6.672, Val loss 6.683
> Ep 1(Step 200): Train loss 6.543, Val loss 6.434
> 1화(300단계) : 성분감 5.772, Val 잃 6.313
> 1화(400단계) : 성분감 5.547, Val 잃 6.249
> Ep 1(500단계): Train loss 6.182, Val loss 6.155
> Ep 1(Step 600): Train loss 5.742, Val loss 6.122
> 1화(700단계) : 열차손실 6.309, Val 손실 5.984
> Ep 1(Step 800): Train loss 5.435, Val loss 5.975
> 1화(900단계) : 열차손실 5.582, Val 손실 5.935
> ...
> Ep 1(31900단계): Train loss 3.664, Val loss 3.946
> Ep 1(32000단계): Train loss 3.493, Val loss 3.939
> Ep 1(32100단계): Train loss 3.940, Val loss 3.961
> 저장된 model_checkpoints/model_pg_32188.pth
> 책 처리 시간 3시간 46분 55초
> 총 경과 시간 3시간 46분 55초
> 남은 책의 예상 도착 시간: 7시간 33분 50초
> 바이트화 파일 2/3: data_small/combined_2.txt
> 훈련 ...
> Ep 1(단계 32200): 설명된 가치 2.982, Val 손실 4.094
> Ep 1(단계 32300): 메리 값 3.920, Val 없음 4.097
> ...


&nbsp;
> **팁:**
> 실제로 macOS 또는 Linux를 사용하는 경우에는 터미널에 인쇄하는 것을 목적으로 `tee`VM을 사용하여 로그인을 출력하는 것이 `log.txt` 파일에 저장되는 것입니다.

```bash
python -u pretraining_simple.py | tee log.txt
```

&nbsp;
> **경고:**
> `gutenberg_preprocessed` 폴더에 있는 ~500Mb 텍스트 파일 중 하나에 대한 교육은 V100 GPU에서 약 4시간이 소요됩니다.
> 폴더에는 47개의 파일이 포함되어 있으며 완료하는 데 약 200시간(1주일 이상)이 소요됩니다. 더 적은 수의 파일에서 실행하고 싶을 수도 있습니다.


&nbsp;
## 디자인 결정 및 개선 사항

이 코드는 교육 목적으로 단순하고 최소한의 내용을 유지하는 데 중점을 둡니다. 모델링 성능과 훈련 효율성을 향상시키기 위해 다음과 같은 방법으로 코드를 개선할 수 있습니다.

1. `prepare_dataset.py`파일을 수정하여 각 도서 파일에서 구텐 베르그 해당 콘텐츠를 제거합니다.
2. 사전 훈련 스크립트를 호출할 때마다 다시 토큰화할 필요가 없도록 데이터 세트를 사전 토큰화하고 토큰화된 형식으로 저장하도록 데이터 준비 및 로드 유틸리티를 업데이트합니다.
3. [부록 D: 훈련 루프에 부가 기능 추가](../../appendix-D/01_main-chapter-code/appendix-D.ipynb)에 소개된 기능, 즉 코사인 사고, 형제 준비 및 부품 클리핑을 추가하여 `train_model_simple`펼쳐업데이트합니다.
4. 사전 훈련 파일을 업데이트하여 최적화 프로그램 상태를 저장하고(5장 *5.4 PyTorch*에서 콘티로드 및 저장, [ch05.ipynb](../../ch05/01_main-chapter-code/ch05.ipynb) 섹션 참조) 기존 모델 및 최적화 프로그램 테스트 포인트를 로드하고 훈련 실행이 중단된 경우 훈련을 계속하는 옵션을 추가합니다.
5. 손실 및 검증 곡선을 실시간으로 보려면 고급 로거(예: 가중치 및 편향)를 추가하세요.
6. DDP를 추가하고 다중 GPU에서 모델을 훈련합니다(부록 A, [DDP-script.py](../../appendix-A/01_main-chapter-code/DDP-script.py)의 *A.9.3 다중 GPU를 훈련하는* 섹션 참조).
7. `previous_chapter.py`펼치기의 `MultiheadAttention` 클래스를 PyTorch의 `nn.functional.scaled_dot_product_attention` 기능을 Flash Attention을 사용하는 [효율적인 Multi-Head Attention 구현](../../ch03/02_bonus_efficient-multihead-attention/mha-implementations.ipynb) 섹션에 구현된 `MHAPyTorchScaledDotProduct` 클래스로 교체합니다.
8. [torch.compile](https://pytorch.org/tutorials/intermediate/torch_compile_tutorial.html)(`model = torch.compile`) 또는 [thunder](https://github.com/Lightning-AI/lightning-thunder)(`model = thunder.jit(model)`)를 통해 모델을 최적화하여 훈련 속도를 높이세요.
9. GaLore(Gradient Low-Rank Projection)를 구현하여 사전 훈련 프레임의 속도를 더욱 환영했습니다. `AdamW` 최적화 프로그램을 [GaLore Python 클래스](https://github.com/jiaweizzhao/GaLore)에서 제공되는 `GaLoreAdamW`으로 대체하면 배터리할 수 있습니다.
