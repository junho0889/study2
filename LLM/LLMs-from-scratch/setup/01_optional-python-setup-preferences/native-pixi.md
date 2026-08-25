# pixi Python 및 통합 관리

이 튜토리얼은 `conda` 및 `pip`과 같은 환경 및 패키지 관리자보다 `pixi`의 기본 큐브를 선호하는 사람들을 쉽게 [`./native-uv.md`](native-uv.md) 문서의 대안입니다.

pixi는 [`./native-uv.md`](native-uv.md)에 설명되어 있어 내부적으로 `uv add`을 사용합니다.

Pixi와 uv는 모두 Python용 최신 패키지 및 환경 관리 도구이지만, pixi는 Python 자산뿐만 아니라 다른 언어(conda와 같은)도 관리하도록 하는 속성의 언어 관리자인 반면, uv는 초고속성을 제공하고 클러스터링된 도구 설치에 최적화된 Python 기능입니다.

다양한 언어(Python 포함) 레스토랑 다양한 언어 클러스터 관리자가 필요하거나 conda와 특별한 지식이 있는 사용자를 관리하는 방식을 선호하는 uv보다 pixi를 사용할 수 있습니다. 자세한 내용은 공식 [pixi 문서](https://pixi.sh/latest/)를 참조하세요.

이 튜토리얼에서는 macOS를 실행하는 컴퓨터를 사용하고 있지만 이 워크 플로는 Linux 시스템과 유사하며 다른 작업에서도 작동할 수 있습니다.

&nbsp;
## 1. 픽시 설치

Pixi는 운영에 따라 다음과 같이 동작할 수 있습니다.

<br>

**macOS 및 Linux**

```bash
curl -fsSL https://pixi.sh/install.sh | sh
```

또는

```bash
wget -qO- https://pixi.sh/install.sh | sh
```

<br>

**창**

공식 [문서](https://pixi.sh/latest/installation/#__tabbed_1_2)에서 설치 프로그램을 다운로드하거나 PowerShell 복합을 실행하세요.



> **참고:**
> 특별한 옵션은 공식 [pixi 문서](https://pixi.sh/latest/)를 참조하세요.


&nbsp;
## 1. 파이썬 설치

Pixi를 사용하여 Python을 사용하실 수 있습니다.

```bash
pixi add python=3.10
```

> **참고:**
> PyTorch 호환성을 최신 릴리스보다 최소 2개 이전 버전의 Python 버전을 설치하는 것이 좋습니다. 예를 들어 최신 버전이 Python 3.13이라면 버전 3.10이나 3.11을 설치하는 것이 좋습니다. [python.org](https://www.python.org)를 방문하면 최신 Python 버전을 서비스하실 수 있습니다.

&nbsp;
## 3. Python 패키지 및 설명 아이템 설치

`pixi.toml` 파일(예: 이 GitHub 입체의 확장에 있는 파일)에서 필요한 모든 클러스터를 사용하여 파일이 터미널 세션 다음과 관련하여 가정하고 복합을 실행합니다.

```bash
pixi install
```

> **참고:**
> 오류가 발생하여 원인이 발생한 경우(예: Windows를 사용하는 경우)로 서명된 pip: `pixi run pip install -U -r requirements.txt` 대체할 수 있습니다.

기본적으로 `pixi install`은 프로젝트와 관련하여 가상 환경을 생성합니다.

`pixi add`을 통해 `pixi.toml`에 의해 보증되지 않은 새 밴드를 사용할 수 있습니다. 예를 들면 다음과 같습니다.

```bash
pixi add packaging
```

예를 들어 `pixi remove`을(를) 통해 패키지를 제거할 수 있습니다.

```bash
pixi remove packaging
```

&nbsp;
## 4. Python 코드 실행

이제 저장소에서 코드를 실행할 수 있는 환경이 준비되었습니다.

선택적으로 이 장소에서 `python_environment_check.py` 펼쳐져 있는 환경을 표시할 수 있습니다.

```bash
pixi run python setup/02_installing-python-libraries/python_environment_check.py
```

<br>

**JupyterLab 실행**

다음을 통해 JupyterLab을 통해 로그인할 수 있습니다.

```bash
pixi run jupyter lab
```


---

질문이요? [토론 카운터](https://github.com/rasbt/LLMs-from-scratch/discussions)를 통해 보내드립니다.
