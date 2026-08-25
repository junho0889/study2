# 사전 교육 LLM과 다양한 기능을 제공하는 사용자 인터페이스 구축



이 폴더 지지에는 같이 5명의 사전 훈련된 LLM과 광대역 기능을 적용하기 위해 ChatGPT와 사용자 인터페이스를 실행하기 위한 코드가 포함되어 있습니다.



![Chainlit UI 예시](https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/chainlit/chainlit-orig.webp)



이 사용자 인터페이스를 구현하기 위해 우리는 오픈 소스 [Chainlit Python 패키지](https://github.com/Chainlit/chainlit)를 사용합니다.

&nbsp;
## 1단계: 종속성 설치

먼저 `chainlit` 패키지를 다음을 통해 설치합니다.

```bash
pip install chainlit
```

(또는 `pip install -r requirements-extra.txt`을(를) 실행합니다.)

&nbsp;
## 2단계: `app`코드 실행

이 폴더에는 2개의 파일이 포함되어 있습니다.

1. [`app_orig.py`](app_orig.py): 이 파일은 원래 OpenAI에서 GPT-2 플레이를 로드하고 사용합니다.
2. [`app_own.py`](app_own.py): 이 파일은 5장에서 생성한 GPT-2 컨텐츠를 로드하고 사용합니다. 이 경우 [`../01_main-chapter-code/ch05.ipynb`](../01_main-chapter-code/ch05.ipynb) 파일을 먼저 실행해야 합니다.

(자세한 내용을 알아보려면 이 파일을 열고 검사하세요.)

UI 서버를 시작하려면 터미널에서 다음 다양한 중 하나를 실행하세요.

```bash
chainlit run app_orig.py
```

또는

```bash
chainlit run app_own.py
```

위의 복잡한 중 하나를 실행하면 모델과 다양한 효과를 가질 수 있는 새 브라우저가 탭이 있습니다. 브라우저 탭이 자동으로 열리지 서버 서버를 검사하고 외부 주소를 브라우저 주소 표시줄에 복사합니다(특별하게 주소는 `http://localhost:8000`).