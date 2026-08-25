# 파이썬 설정 팁



Python을 설치하고 환경을 설정하는 방법에는 여러 가지가 있습니다. 여기에서는 자신을 공유합니다.

<br>

> **참고:**
> Google Colab에서 노트북을 실행 중이고 극한성을 선택하려면 노트북 상단의 새 셀에서 다음 코드를 실행하고 이 튜토리얼의 나머지 부분을 건너뛰세요.
> `pip install uv && uv pip install --system -r https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/refs/heads/main/requirements.txt`

아래 섹션에서는 Python 환경과 패키지를 관리하는 방법을 설명합니다.

저는 [Conda](https://anaconda.org/anaconda/conda) 및 [pip](https://pypi.org/project/pip/)를 오랫동안 처리하는 스토리지에는 클러스터를 설치하고 통기성 처리하는 더 빠른 방법을 제공하는 [uv](https://github.com/astral-sh/uv)가 크게 주목받았습니다.

2025년에는 현대적인 접근 방식으로 * 옵션 1: uv 사용*으로 시작하는 것이 좋습니다. *옵션 1*에 문제가 발생하면 *옵션 2: Conda 사용*을 고려하세요.

이 튜토리얼에서는 macOS를 실행하는 컴퓨터를 사용하고 있지만 이 워크 플로는 Linux 시스템과 유사하며 다른 작업에서도 작동할 수 있습니다.


&nbsp;
# 옵션 1: uv 사용

이 섹션에서는 `uv pip` 인터페이스를 통해 `uv`을 사용하는 Python 설정 및 패키지 설치 절차를 안내합니다. `uv pip` 인터페이스는 기본적으로 `uv` 복합보다 이전에 pip를 사용하는 대부분의 Python 사용자에게 있지만 더 편안할 수 있습니다.

&nbsp;
> **참고:**
> Python을 설치하고 `uv`을 사용하는 다른 방법이 있습니다. 예를 들어 `uv`을 통해 Python을 설치하고 `uv pip install` 대신 `uv add`을 사용하면 더욱 빠르게 직접 관리할 수 있습니다.
>
> macOS 또는 Linux 사용자이고 기본 `uv` 조합을 선호하는 경우 [./native-uv.md 튜토리얼](./native-uv.md)를 참조하세요. 또한 공식 [`uv` 문서](https://docs.astral.sh/uv/)를 확인하는 것이 좋습니다.
>
> `uv add`삽입은 Windows 사용자에게도 적용됩니다. 그러나 `pyproject.toml`의 일부는 Windows에서 문제를 해결하는 경우입니다. 따라서 Windows 사용자의 경우 `uv add`과 축소 `pixi add`운동 플로트를 `pixi`을 대신 인사 드립니다. 자세한 내용은 [./native-pixi.md 튜토리얼](./native-pixi.md)을 참조하세요.
>
> `uv add` 및 `pixi add`은 추가 속도 기능을 제공하지만 `uv pip`이보다 더 사용자 친화적이기 때문에 먼저 출발 지점을 생각합니다. 그러나 Python 패키지 관리를 처음 사용하는 경우 기본 `uv` 인터페이스는 처음부터 배울 수 있는 좋은 기회가 있습니다. 지금은 `uv`을 사용하는 방식이지만 `pip` 및 `conda`에서 오는 경우가 더 많이 더 많은 것을 깨달았습니다.




&nbsp;
## 1. Python을 설치하지 않은 경우

이전에 시스템에 Python을 수동으로 설치해야 합니다. 따라서 내장 Python 설치와 충돌로 인해 문제가 발생할 수 있는 가능성을 방지하는 데 도움이 됩니다.

하지만 이전에 시스템에 Python을 설치하는 것이 터미널에서 다음 코드를 실행하여 최신 버전의 Python(3.10 이상 권장)이 설치되어 있는지 확인하세요.

```bash
python --version
```
3.10 이상을 반환하는 경우 추가 조치가 필요하지 않습니다.

&nbsp;
> **참고:**
> `python --version`이 Python 버전이 설치되지 않은 경우 시스템이 `python3`큐브를 대신 사용하도록 구성할 수 있도록 `python3 --version`를 확인하는 것이 아닙니다.

&nbsp;
> **참고:**
> PyTorch 호환성을 최신 릴리스보다 최소 2개 이전 버전의 Python 버전을 설치하는 것이 좋습니다. 예를 들어 최신 버전이 Python 3.13이라면 버전 3.10이나 3.11을 설치하는 것이 좋습니다.

Python이 설치되지 않았거나 이전 버전의 경우 아래 설명에 따라 다른 설명을 할 수 있습니다.

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/uv-setup/python-not-found.png" width="500" height="auto" alt="No Python Found">

<br>

**리눅스(우분투/데비안)**

```bash
sudo apt update
sudo apt install python3.10 python3.10-venv python3.10-dev
```

<br>

**맥OS**

Homebrew를 사용하는 경우 다음을 사용하여 Python을 설치합니다.

```bash
brew install python@3.10
```

또는 공식 웹사이트 [https://www.python.org/downloads/](https://www.python.org/downloads/)에서 설치 프로그램을 다운로드하여 실행하세요.


<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/uv-setup/python-version.png" width="700" height="auto" alt="Python version">

<br>

**창**

공식 웹사이트: [https://www.python.org/downloads/](https://www.python.org/downloads/)에서 설치 프로그램을 다운로드하고 실행하세요.


&nbsp;

## 2. 가상 환경 만들기

OS가 의존할 수 있는 시스템 전체 보안을 수정하지 않고 외부에 가상 환경에 Python을 설치하는 것이 좋습니다. 현재 폴더에 있는 환경을 더욱 쉽게 만들 수 있습니다.

<br>

**1. UV ** 설치

```bash
pip install uv
```

<br>

**2. 가상 환경 생성**

```bash
uv venv --python=python3.10
```

<br>

**3. 가상 환경 활성화**

```bash
source .venv/bin/activate
```

&nbsp;
> **참고:**
> Windows를 사용하는 경우 위의 콤보를 `source .venv/Scripts/activate` 또는 `.venv/Scripts/activate`로 인해 할 수도 있습니다.



새 터미널 세션을 함께해야 할 때마다 환경을 활성화해야 합니다. 예를 들어, 터미널 컴퓨터를 다시 시작하고 프로젝트 프로젝트를 계속 진행하려면 `source .venv/bin/activate`에서 실제 환경을 실행하여 다시 활성화하세요.

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/uv-setup/venv-activate-1.png" width="600" height="auto" alt="Venv activated">

선택적으로 `deactivate`복합을 실행하여 환경에 따라 선택할 수 있습니다.

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/uv-setup/venv-activate-2.png" width="800" height="auto" alt="Venv deactivated">

&nbsp;
## 3. 패키지 설치

가상 환경을 활성화한 후 `uv`을 사용하여 Python 귀걸이를 사용할 수 있습니다. 예를 들어:

```bash
uv pip install packaging
```

`requirements.txt` 파일(예: 이 GitHub 입체의 확장에 있는 파일)에서 필요한 모든 클러스터를 사용하여 파일이 터미널 세션 다음과 관련하여 가정하고 복합을 실행합니다.

```bash
uv pip install -r requirements.txt
```


또는 저장소에서 직접 최신 종속성을 설치하십시오.

```bash
uv pip install -r https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/refs/heads/main/requirements.txt
```


<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/uv-setup/uv-install.png" width="700" height="auto" alt="Uv install">

&nbsp;

> **참고:**
> 특정 PDF를 사용하는 경우(예: Windows를 사용하는 경우)로 인해 위의 다음과 같은 문제가 있는 경우 일반 pip를 사용하는 것이 더 있을 수 있습니다.
> `pip install -r requirements.txt`
> 또는
> `pip install -U -r https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/refs/heads/main/requirements.txt`

&nbsp;

> **보너스 자료에 대한 선택적 종속성:**
> 센서 데이터 전체에 사용되는 힘을 강화하기 위해 최대한 활용하도록 `bonus`수정 그룹을 모형화하도록 해주세요.
> `uv pip install --group bonus`
> 나중에 선택 보너스 자료를 확인하기 때문에 따로 설치하고 싶지 않을 때 유용합니다.

<br>

**설정 마무리 중**

그게 다야! 이제 저장소에서 코드를 실행할 수 있는 환경이 준비되었습니다.

이리포지토리에서 `python_environment_check.py`파일을 실행하여 환경 선택을 찾을 수 있습니다.

```bash
python setup/02_installing-python-libraries/python_environment_check.py
```

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/uv-setup/env-check.png" width="700" height="auto" alt="Environment check">

특정 패키지에 문제가 발생하면 다음을 사용하여 다시 설치해 보세요.

```bash
uv pip install packagename
```

(여기서 `packagename`은 자리 표시자 이름으로 문제가 있는 패키지로 이름을 코팅해야 합니다.)

문제가 발생하면 GitHub에서 [토를 그냥 보세요](https://github.com/rasbt/LLMs-from-scratch/discussions)를 고려하거나 아래의 * 옵션 2: Conda 사용* 섹션을 통해 파티해 보세요.

<br>

**코드 작업 시작**

모든 설정 파일 작업을 계속하세요. 예를 들어 다음을 실행하여 [JupyterLab](https://jupyterlab.readthedocs.io/en/latest/)을 시작합니다.

```bash
jupyter lab
```

&nbsp;
> **참고:**
> jupyter lab 큐에 문제가 발생하는 경우 외부 환경 내 전체 로그인에서 시작됩니다. 예를 들어 Linux/macOS에서는 `.venv/bin/jupyter lab`을 사용하고 Windows에서는 `.venv\Scripts\jupyter-lab`을 사용합니다.

&nbsp;

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/uv-setup/jupyter.png" width="900" height="auto" alt="Uv install">

&nbsp;
<br>
<br>
&nbsp;

# 옵션 2: Conda 사용



이 섹션에서는 [miniforge](https://github.com/conda-forge/miniforge)를 [`conda`](https://www.google.com/search?client=safari&rls=en&q=conda&ie=UTF-8&oe=UTF-8)을 통해 사용하는 Python 설정 및 설정 절차를 안내합니다.

이 튜토리얼에서는 macOS를 실행하는 컴퓨터를 사용하고 있지만 이 워크 플로는 Linux 시스템과 유사하며 다른 작업에서도 작동할 수 있습니다.


&nbsp;
## 1. Miniforge를 다운로드하고 설치합니다.

GitHub [여기](https://github.com/conda-forge/miniforge)에서 miniforge를 다운로드하세요.

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/01_optional-python-setup-preferences/download.png" alt="download" width="600px">

모니터에 따라 `.sh`(macOS, Linux) 또는 `.exe` 파일(Windows)을 다운로드해야 합니다.

`.sh` 파일의 경우 복합형 터미널을 유지하기 위해 다음 복합기를 실행합니다.

```bash
sh ~/Desktop/Miniforge3-MacOSX-arm64.sh
```

여기 `Desktop/`은 Miniforge 설치 프로그램이 다운로드된 폴더입니다. 컴퓨터에서는 `Downloads/`으로 인해 할 수도 있습니다.

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/01_optional-python-setup-preferences/miniforge-install.png" alt="miniforge-install" width="600px">

다음으로 다운로드 지침을 종료하여 "입력"을 확인하세요.


&nbsp;
## 2. 새로운 가상 환경 생성

`LLMs`이라는 새로운 가상 환경을 생성하는 것을 권장합니다.

```bash
conda create -n LLMs python=3.10
```

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/01_optional-python-setup-preferences/new-env.png" alt="new-env" width="600px">

> 많은 과학 컴퓨팅 클래스는 최신 버전의 Python을 즉시 지원하지 않습니다. 따라서 PyTorch를 사용하면 한두 가지 릴리스 이전의 Python 버전을 사용하는 것이 좋습니다. 예를 들어 최신 버전의 Python이 3.13인 경우 Python 3.10 또는 3.11을 사용하는 것이 좋습니다.

그런 다음 새 가상 환경을 활성화합니다(새 터미널 창이나 탭을 열 때마다 활성화해야 함).

```bash
conda activate LLMs
```

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/01_optional-python-setup-preferences/activate-env.png" alt="activate-env" width="600px">


&nbsp;
## 선택사항: 터미널 스타일 지정

어떤 가상 환경의 활성화 여부를 확인하여 터미널의 스타일을 내부적으로 원하지 않을 수 있습니다. [Oh My Zsh](https://github.com/ohmyzsh/ohmyzsh) 프로젝트를 확인하세요.

&nbsp;
## 3. 새로운 Python 라이브러리입니다



새로운 Python 라이브러리를 설치하려면 이제 `conda` 패키지 설치 프로그램을 사용할 수 있습니다. 예를 들어 다음과 같이 [JupyterLab](https://jupyter.org/install) 및 [watermark](https://github.com/rasbt/watermark)를 표시할 수 있습니다.

```bash
conda install jupyterlab watermark
```

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/01_optional-python-setup-preferences/conda-install.png" alt="conda-install" width="600px">



`pip`을(를) 사용하여 활동하는 모습도 있습니다. 기본적으로 `pip`은 새로운 `LLms` conda 환경에 연결되어야 합니다.

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/01_optional-python-setup-preferences/check-pip.png" alt="check-pip" width="600px">

&nbsp;
## 4. PyTorch 설치

PyTorch는 pip를 사용하여 다른 Python 하우징과 동일하게 표시될 수 있습니다. 예를 들어:

```bash
pip install torch
```

그러나 PyTorch는 CPU 및 GPU 호환을 통해 전체 내부 공간에 위치 추가 설정 및 설명이 있을 수 있습니다(자세한 내용 책은 *A.1.3 PyTorch 설치* 참조).

또한 공식 PyTorch 웹사이트 [https://pytorch.org](https://pytorch.org)에서 가이드 메뉴를 추천해 드립니다.

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/01_optional-python-setup-preferences/pytorch-installer.jpg" width="600px">

&nbsp;
## 5. 이 책에 사용된 Python 패키지 및 라이브러리 설치

필수 라이브러리 설치 방법은 [이 책에 사용된 Python 패키지 및 라이브러리 설치](../02_installing-python-libraries/README.md) 문서를 참조하세요.

<br>

---




질문이요? [토론 카운터](https://github.com/rasbt/LLMs-from-scratch/discussions)를 통해 보내드립니다.
