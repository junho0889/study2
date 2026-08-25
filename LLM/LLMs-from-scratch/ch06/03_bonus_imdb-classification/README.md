# 50,000개의 IMDb 영화 리뷰가 포함된 추가 실험

## 개요

이 폴더에는 6장(디코더 스타일) GPT-2(2018) 모델을 [BERT(2018)](https://arxiv.org/abs/1810.04805), [RoBERTa(2019)](https://arxiv.org/abs/1907.11692) 및 [ModernBERT와 같은 스타일 LLM과 등록하기 추가 실험이 포함되어 있습니다. (2024)](https://arxiv.org/abs/2412.13663). 대신 6개의 작은 SPAM 데이터 세트를 사용하여 리뷰어가 영화를 좋아하는지 여부를 예측하여 이진 정도 목표와 함께 IMDb의 50,000개 영화 리뷰 데이터([데이터 소스](https://ai.stanford.edu/~amaas/data/sentiment/))를 사용하고 있습니다. 참여하는 모임은 50%입니다.





|       | 모델 | 테스트 정확도 |
| ----- | ---------------------------- | ------------- |
| **1** | 124M GPT-2 기준선 | 91.88% |
| **2** | 3억 4천만 BERT | 90.89% |
| **3** | 66M 디스플레이 버트 | 91.40% |
| **4** | 355M 로버타 | 92.95% |
| **5** | 304M DeBERTa-v3 | 94.69% |
| **6** | 149M 모던버트 | 93.79% |
| **7** | 395M ModernBERT 대형 | 95.07% |
| **8** | 로지스틱 회귀 기준선 | 88.85% |






&nbsp;
## 1단계: 종속성 설치

다음을 통해 추가 종속성을 설치하십시오.

```bash
pip install -r requirements-extra.txt
```

&nbsp;
## 2단계: 데이터세트 다운로드

코드는 IMDb([데이터세트 소스](https://ai.stanford.edu/~amaas/data/sentiment/))의 50,000개 영화 리뷰를 통해 영화 리뷰가 긍정적으로 알려짐을 알려드립니다.

다음 코드를 실행하여 `train.csv`, `validation.csv` 및 `test.csv` 데이터를 설정하여 생성합니다.

```bash
python download_prepare_dataset.py
```


&nbsp;
## 3단계: 모델 실행

&nbsp;
### 1) 124M GPT-2 기준선

6장에서 사용 가능한 124M GPT-2 모델은 모든 사람들을 위해 사전 교육을 시작했습니다.

```bash
python train_gpt.py --trainable_layers "all" --num_epochs 1
```

```
Ep 1 (Step 000000): Train loss 3.706, Val loss 3.853
Ep 1 (Step 000050): Train loss 0.682, Val loss 0.706
...
Ep 1 (Step 004300): Train loss 0.199, Val loss 0.285
Ep 1 (Step 004350): Train loss 0.188, Val loss 0.208
Training accuracy: 95.62% | Validation accuracy: 95.00%
Training completed in 9.48 minutes.

Evaluating on the full datasets ...

Training accuracy: 95.64%
Validation accuracy: 92.32%
Test accuracy: 91.88%
```


<br>

---

<br>

&nbsp;
### 2) 3억 4천만 BERT


340M 별도 별도 스타일 [BERT](https://arxiv.org/abs/1810.04805) 모델:

```bash
python train_bert_hf.py --trainable_layers "all" --num_epochs 1 --model "bert"
```

```
Ep 1 (Step 000000): Train loss 0.848, Val loss 0.775
Ep 1 (Step 000050): Train loss 0.655, Val loss 0.682
...
Ep 1 (Step 004300): Train loss 0.146, Val loss 0.318
Ep 1 (Step 004350): Train loss 0.204, Val loss 0.217
Training accuracy: 92.50% | Validation accuracy: 88.75%
Training completed in 7.65 minutes.

Evaluating on the full datasets ...

Training accuracy: 94.35%
Validation accuracy: 90.74%
Test accuracy: 90.89%
```

<br>

---

<br>

&nbsp;
### 3) 66M DistilBERT

66M 부분 공유 구성 [DistilBERT](https://arxiv.org/abs/1910.01108) 모델(340M 부분 부분 BERT 모델에서 추출), 사전인변환으로 시작하고 마지막 변환기 블록 전환만 가능합니다.



```bash
python train_bert_hf.py --trainable_layers "all" --num_epochs 1 --model "distilbert"
```

```
Ep 1 (Step 000000): Train loss 0.693, Val loss 0.688
Ep 1 (Step 000050): Train loss 0.452, Val loss 0.460
...
Ep 1 (Step 004300): Train loss 0.179, Val loss 0.272
Ep 1 (Step 004350): Train loss 0.199, Val loss 0.182
Training accuracy: 95.62% | Validation accuracy: 91.25%
Training completed in 4.26 minutes.

Evaluating on the full datasets ...

Training accuracy: 95.30%
Validation accuracy: 91.12%
Test accuracy: 91.40%
```
<br>

---

<br>

&nbsp;
### 4) 3억 5500만 로버타

355M 부분 스타일 [RoBERTa](https://arxiv.org/abs/1907.11692) 모델은 사전 학습된 플레이어로 시작하여 마지막 변환기 블록과 출력 레이어만 학습합니다.


```bash
python train_bert_hf.py --trainable_layers "last_block" --num_epochs 1 --model "roberta" 
```

```
Ep 1 (Step 000000): Train loss 0.695, Val loss 0.698
Ep 1 (Step 000050): Train loss 0.670, Val loss 0.690
...
Ep 1 (Step 004300): Train loss 0.083, Val loss 0.098
Ep 1 (Step 004350): Train loss 0.170, Val loss 0.086
Training accuracy: 98.12% | Validation accuracy: 96.88%
Training completed in 11.22 minutes.

Evaluating on the full datasets ...

Training accuracy: 96.23%
Validation accuracy: 94.52%
Test accuracy: 94.69%
```

<br>

---

<br>

&nbsp;
### 5) 304M DeBERTa-v3

304M 별도 스타일 [DeBERTa-v3](https://arxiv.org/abs/2111.09543) 모델입니다. DeBERTa-v3는 분리된 주의와 강력한 위치를 통해 이전 버전을 개선했습니다.


```bash
python train_bert_hf.py --trainable_layers "all" --num_epochs 1 --model "deberta-v3-base"
```

```
Ep 1 (Step 000000): Train loss 0.689, Val loss 0.694
Ep 1 (Step 000050): Train loss 0.673, Val loss 0.683
...
Ep 1 (Step 004300): Train loss 0.126, Val loss 0.149
Ep 1 (Step 004350): Train loss 0.211, Val loss 0.138
Training accuracy: 92.50% | Validation accuracy: 94.38%
Training completed in 7.20 minutes.

Evaluating on the full datasets ...

Training accuracy: 93.44%
Validation accuracy: 93.02%
Test accuracy: 92.95%
```

<br>

---

<br>



&nbsp;
### 6) 1억 4900만 모던버트

[ModernBERT(2024)](https://arxiv.org/abs/2412.13663)는 축소된 연결 및 GLU(게이트 장치)와 같은 개선된 사항을 통합하여 성능을 향상시키는 BERT의 최적화 재구현입니다. BERT는 원래 사전 훈련 목표를 유지하면서 최신 하드웨어에서 가장 빠른 성능과 더 나은 확장성을 갖춘 배터리입니다.

```bash
python train_bert_hf.py --trainable_layers "all" --num_epochs 1 --model "modernbert-base"
```



```
Ep 1 (Step 000000): Train loss 0.699, Val loss 0.698
Ep 1 (Step 000050): Train loss 0.564, Val loss 0.606
...
Ep 1 (Step 004300): Train loss 0.086, Val loss 0.168
Ep 1 (Step 004350): Train loss 0.160, Val loss 0.131
Training accuracy: 95.62% | Validation accuracy: 93.75%
Training completed in 10.27 minutes.

Evaluating on the full datasets ...

Training accuracy: 95.72%
Validation accuracy: 94.00%
Test accuracy: 93.79%
```

<br>

---

<br>


&nbsp;
### 7) 395M ModernBERT 대형

동일하지만 더 큰 ModernBERT 변형을 사용합니다.

```bash
python train_bert_hf.py --trainable_layers "all" --num_epochs 1 --model "modernbert-large"
```



```
Ep 1 (Step 000000): Train loss 0.666, Val loss 0.662
Ep 1 (Step 000050): Train loss 0.548, Val loss 0.556
...
Ep 1 (Step 004300): Train loss 0.083, Val loss 0.115
Ep 1 (Step 004350): Train loss 0.154, Val loss 0.116
Training accuracy: 96.88% | Validation accuracy: 95.62%
Training completed in 27.69 minutes.

Evaluating on the full datasets ...

Training accuracy: 97.04%
Validation accuracy: 95.30%
Test accuracy: 95.07%
```





<br>

---

<br>

&nbsp;
### 8) 로지스틱 회귀 기준선

scikit-learn [로지스틱 불만](https://sebastianraschka.com/blog/2022/losses-learned-part1.html) 분류를 기준으로 삼습니다.


```bash
python train_sklearn_logreg.py
```

```
Dummy classifier:
Training Accuracy: 50.01%
Validation Accuracy: 50.14%
Test Accuracy: 49.91%


Logistic regression classifier:
Training Accuracy: 99.80%
Validation Accuracy: 88.62%
Test Accuracy: 88.85%
```
