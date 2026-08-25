# 나비와 결합하는 사용자 인터페이스는 GPT 모델을 구축할 수 있습니다.



이 폴더에는 7개의 축소된 GPT 연결 기능을 위해 ChatGPT와 사용자 인터페이스를 실행하기 위한 코드가 포함되어 있습니다.



![Chainlit UI 예시](https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/chainlit/chainlit-sft.webp?2)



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

[`app.py`](app.py) 파일에는 UI 코드 기반이 포함되어 있습니다. 자세히 알아보려면 이 파일을 검사하세요.

이 파일은 7장에서 생성한 GPT-2 컨텐츠를 로드하고 사용합니다. 이 경우 [`../01_main-chapter-code/ch07.ipynb`](../01_main-chapter-code/ch07.ipynb) 파일을 먼저 실행해야 합니다.

UI 서버를 시작하려면 터미널에서 다음 조립을 실행하십시오.

```bash
chainlit run app.py
```

위의 함수를 실행하면 다양한 옵션을 사용할 수 있는 새 브라우저 탭이 있습니다. 브라우저 탭이 자동으로 열리지 서버 서버를 검사하고 외부 주소를 브라우저 주소 표시줄에 복사합니다(특별하게 주소는 `http://localhost:8000`).