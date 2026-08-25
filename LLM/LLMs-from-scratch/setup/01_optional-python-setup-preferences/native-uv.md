# 기본적으로 uv Python 및 패키지 관리

이 튜토리얼은 `uv pip` 인터페이스보다 `uv`의 기본 큐브를 선호하는 사람들을 예시 [README.md](./README.md) 문서의 * 옵션 1: uv* 사용의 대안입니다. `uv pip`는 수입 `pip`보다 빠르지만, `uv`의 기본 인터페이스는 입체 헤드가 적고 PyPCPy 압축 지원 관리에 대한 레거시를 처리할 필요가 있기 때문에 `uv pip`보다 훨씬 더 많습니다.

아래 표에서는 다양한 종속성 및 패키지 관리 접근 방식의 속도를 비교합니다. 속도 비교는 설치된 패키지의 런타임 성능이 아니라 설치 중 패키지 종속성 해결을 구체적으로 나타냅니다. 이 프로젝트에서는 패키지 설치가 일회성 프로세스이므로 설치 속도뿐만 아니라 전반적인 편의성을 고려하여 선호하는 접근 방식을 선택하는 것이 합리적입니다.


| 명령 | 속도 비교 |
|-----------------------|-----------------|
| `conda install <pkg>` | 가장 느림(기준) |
| `pip install <pkg>` | 위보다 2~10배 더 빠름 |
| `uv pip install <pkg>`| 위보다 5-10배 더 빠름 |
| `uv add <pkg>` | 위보다 2~5배 더 빠름 |

이 튜토리얼은 `uv add`에 효과가 있습니다.


표기의 * 옵션 1: [README.md](./README.md)에서 uv* 사용과 동일하게 이 튜토리얼에서 `uv`을 사용하여 Python 설정 및 설정 절차를 안내합니다.

이 튜토리얼에서는 macOS를 실행하는 컴퓨터를 사용하고 있지만 이 워크 플로는 Linux 시스템과 유사하며 다른 작업에서도 작동할 수 있습니다.


&nbsp;
## 1. UV 설치

Uv는 운영에 따라 다음과 같이 동작할 수 있습니다.

<br>

**macOS 및 Linux**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

또는

```bash
wget -qO- https://astral.sh/uv/install.sh | sh
```

<br>

**창**

```bash
powershell -c "irm https://astral.sh/uv/install.ps1 | more"
```

&nbsp;

> **참고:**
> 더 많은 설치 옵션은 공식 [uv 문서](https://docs.astral.sh/uv/getting-started/installation/#standalone-installer)를 참조하세요.

&nbsp;
## 2. Python 패키지 및 설명 아이템 설치

`pyproject.toml` 파일(예: 이 GitHub 입체의 확장에 있는 파일)에서 필요한 모든 클러스터를 사용하여 파일이 터미널 세션 다음과 관련하여 가정하고 복합을 실행합니다.

```bash
uv sync --dev --python 3.11
```

> **참고:**
> 시스템에 Python 3.11을 사용할 수 없는 경우 uv가 다운로드되어 설치됩니다.
> PyTorch 호환성을 최신 릴리스보다 최소 1~3 버전 이전의 Python 버전을 사용하는 것이 좋습니다. 예를 들어 최신 버전이 Python 3.13이라면 버전 3.10, 3.11, 3.12를 사용하는 것이 아닙니다. [python.org](https://www.python.org/downloads/)를 방문하여 최신 Python 버전을 추가할 수 있습니다.

> **참고:**
> 특정 범퍼성(예: Windows를 사용하는 경우)으로 인해 위의 다음으로 인해 문제가 있는 경우 일반 pip로 대체할 수 있습니다.
> `uv add pip`
> `uv run python -m pip install -U -r requirements.txt`


위의 `uv sync` 마우스는 `.venv` 하위 폴더를 통해 별도의 가상 환경을 생성합니다. (가상환경을 삭제하고 처음부터 다시 시작하고 원하는 경우에는 `.venv` 폴더만 삭제하는 경우입니다.)

`uv add`을 통해 `pyproject.toml`에 의해 보증되지 않은 새 밴드를 사용할 수 있습니다. 예를 들면 다음과 같습니다.

```bash
uv add packaging
```

예를 들어 `uv remove`을(를) 통해 패키지를 제거할 수 있습니다.

```bash
uv remove packaging
```



&nbsp;
## 3. Python 코드 실행

<br>

이제 저장소에서 코드를 실행할 수 있는 환경이 준비되었습니다.

선택적으로 이 장소에서 `python_environment_check.py` 펼쳐져 있는 환경을 표시할 수 있습니다.

```bash
uv run python setup/02_installing-python-libraries/python_environment_check.py
```



<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/uv-setup/uv-run-check.png?1" width="700" height="auto" alt="Uv install">


<br>

**JupyterLab 실행**

다음을 통해 JupyterLab을 통해 로그인할 수 있습니다.

```bash
uv run jupyter lab
```

**`uv run` 건너뛰기**

`uv run` 입력이 번거롭다면 아래 설명에 따라 가상 환경을 수동으로 활성화할 수 있습니다.

macOS/Linux의 경우:

```bash
source .venv/bin/activate
```

Windows(PowerShell)의 경우:

```bash
.venv\Scripts\activate
```

그런 다음 다음을 통해 스크립트를 실행할 수 있습니다.

```bash
python script.py
```

다음을 통해 JupyterLab을 시작합니다.

```bash
jupyter lab
```

&nbsp;
> **참고:**
> jupyter lab 큐에 문제가 발생하는 경우 외부 환경 내 전체 로그인에서 시작됩니다. 예를 들어 Linux/macOS에서는 `.venv/bin/jupyter lab`을 사용하고 Windows에서는 `.venv\Scripts\jupyter-lab`을 사용합니다.

&nbsp;


&nbsp;

## 선택사항: 가상 환경을 수동으로 관리

또는 `uv pip install`을(를) 사용하여 직접 지불합니다. `uv add`처럼 `uv.lock` 파일에 권한을 부여하지 않도록 주의하세요. 또한 가상 환경을 수동으로 생성하고 활성화해야 합니다.

<br>

**1. 새로운 가상 환경 생성**

다음 조립체를 실행하여 새 `.venv` 하위 폴더를 통해 저장될 새 가상 환경을 수동으로 생성합니다.

```bash
uv venv --python=python3.10
```

<br>

**2. 가상 환경 활성화**

다음으로 이 새로운 가상 환경을 활성화해야 합니다.

macOS/Linux의 경우:

```bash
source .venv/bin/activate
```

Windows(PowerShell)의 경우:

```bash
.venv\Scripts\activate
```

<br>

**3. 종속성 설치**

마지막으로 `uv pip` 인터페이스를 사용하여 원격 위치에서 활동할 수 있습니다.

```bash
uv pip install -U -r https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/refs/heads/main/requirements.txt
```



---

질문이요? [토론 카운터](https://github.com/rasbt/LLMs-from-scratch/discussions)를 통해 보내드립니다.
