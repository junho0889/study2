# 인터페이스 인터페이스로 처음부터 Qwen3



이 폴더에는 사전 훈련된 Qwen3 모델과 더 많은 것을 적용하기 위해 ChatGPT와 사용자 인터페이스를 실행하기 위한 기능이 포함되어 있습니다.



![Chainlit UI 예시](https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/qwen/qwen3-chainlit.gif)



이 사용자 인터페이스를 구현하기 위해 우리는 오픈 소스 [Chainlit Python 패키지](https://github.com/Chainlit/chainlit)를 사용합니다.

&nbsp;
## 1단계: 종속성 설치

먼저 다음을 통해 [requirements-extra.txt](requirements-extra.txt) 목록에서 `chainlit`패밀리와 속성을 설치합니다.

```bash
pip install -r requirements-extra.txt
```

또는 `uv`을(를) 사용하는 경우:

```bash
uv pip install -r requirements-extra.txt
```



&nbsp;

## 2단계: `app`코드 실행

이 폴더에는 2개의 파일이 포함되어 있습니다.

1. [`qwen3-chat-interface.py`](qwen3-chat-interface.py): 이 파일은 사고 모드에서 Qwen3 0.6B 모델을 로드하고 사용합니다.
2. [`qwen3-chat-interface-multiturn.py`](qwen3-chat-interface-multiturn.py) : 동일하지만 기록을 기억하도록 구성합니다.

(자세한 내용을 알아보려면 이 파일을 열고 검사하세요.)

UI 서버를 시작하려면 터미널에서 다음 다양한 중 하나를 실행하세요.

```bash
chainlit run qwen3-chat-interface.py
```

또는 `uv`을(를) 사용하는 경우:

```bash
uv run chainlit run qwen3-chat-interface.py
```

위의 복잡한 중 하나를 실행하면 모델과 다양한 효과를 가질 수 있는 새 브라우저가 탭이 있습니다. 브라우저 탭이 자동으로 열리지 서버 서버를 검사하고 외부 주소를 브라우저 주소 표시줄에 복사합니다(특별하게 주소는 `http://localhost:8000`).
