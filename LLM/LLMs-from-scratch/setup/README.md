# 선택적 설정 지침


이 문서에는 머신을 설정하고 이 저장소의 코드를 사용하는 다양한 접근 방식이 나열되어 있습니다. 위에서 아래로 다양한 섹션을 탐색한 다음 귀하의 요구 사항에 가장 적합한 접근 방식을 결정하는 것이 좋습니다.

&nbsp;

## 빠른 시작

이미 Python이 설치되는 경우 시작하는 가장 빠른 방법은 이 코드를 사용하기 위해 컴퓨터 사용자로 다음 pip 분할하여 분리를 실행하여 [../requirements.txt](../requirements.txt) 파일에서 패키지를 요구하는 사항을 설치하는 것입니다.

```bash
pip install -r requirements.txt
```

<br>

> **참고:** Google Colab 노트북을 실행 중이고 최대한 활용하려면 노트북 상단의 새 셀에서 다음 코드를 실행하기만 하면 됩니다.
> `pip install uv && uv pip install --system -r https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/refs/heads/main/requirements.txt`
> 선택적으로 수입을 복제한 후 프로젝트 외부에서 `uv pip install --group bonus`이 포함된 모든 자료에 대한 확장력을 설치합니다. 나중에 선택해야 할 자료가 있는 경우에 유용하지 않은 경우가 있습니다.



여기에서는 내 컴퓨터에 Python 환경을 설정하는 방식으로 공유합니다.

<br>
<br>

[![동영상 링크](https://img.youtube.com/vi/yAcWnfsZhzo/0.jpg)](https://www.youtube.com/watch?v=yAcWnfsZhzo)


&nbsp;
# 로컬 설정

이 섹션에서는 이 책의 코드를 제안하기 위해 권장 사항을 제공합니다. 이 책의 주요 장에 있는 테이블은 내부에 노트북에서 실행하기 위한 소형 하드웨어가 필요하지 않습니다. M3 MacBook Air 노트북에서 모든 주요 에피소드를 테스트했습니다. 또한 노트북이나 데스크탑이나 컴퓨터에 NVIDIA GPU가 있는 경우가 자동으로 활용됩니다.

&nbsp;
## 파이썬 설정

아직까지 Python이 설정되지 않은 경우 다음 노트에 개인 Python 설정 기본 설정에 대해 작성되었습니다.

- [01_선택적-python-setup-preferences](./01_선택적-python-setup-preferences)
- [02_installing-python-libraries](./02_installing-python-libraries)

아래의 *DevContainers 사용* 섹션에서는 컴퓨터에 최적화된 에너지 설치하기 방식을 간략하게 설명합니다.

&nbsp;

## Docker DevContainer 사용

위의 *Python 설정* 섹션 대신 프로젝트의 추진력 성능 구성을 포기하는 개발 설정을 선호하는 경우 Docker를 사용하는 것이 매우 솔루션입니다. 이 접근 방식을 사용하면 소프트웨어와 모듈을 수동으로 표시해야 하며, 개발 환경이 여기에 포함됩니다. Docker 설정 및 DevContainer 사용에 대한 추가 지침을 찾을 수 있습니다.

- [03_선택적-docker-환경](03_선택적-docker-환경)

&nbsp;

## Visual Studio 코드 편집기

코드 편집기에는 좋은 옵션이 많이 있습니다. 내가 선호하는 선택은 인기 있는 오픈 소스 [Visual Studio Code(VSCode)](https://code.visualstudio.com) 편집기입니다. 이 편집기는 많은 유용한 기능과 확장 기능으로 찾을 수 있습니다(자세한 내용은 아래 *VSCode 확장* 섹션 참조). macOS, Linux 및 Windows용 다운로드 지침은 [기본 VSCode 웹사이트](https://code.visualstudio.com)에서 확인할 수 있습니다.

&nbsp;

## VSCode 확장

Visual Studio Code(VSCode)를 기본 코드 편집기로 사용하는 경우 `.vscode` 하위 폴더에서 마블 확장 부품을 찾을 수 있습니다. 이러한 확장은 내부에 유용한 기능과 도구를 제공합니다.

이를 설치하려면 VSCode에서 "설정" 폴더를 보관하세요(파일 -> 폴더를 보관하세요...) 오른쪽 하단에 있는 팝업 메뉴에서 "설치" 버튼을 클릭하세요.

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/README/vs-code-extensions.webp?1" alt="1" width="700">

또는 `.vscode` 확장 폴더를 이 GitHub 외부로 이동할 수 있습니다.

```bash
mv setup/.vscode ./
```

그런 다음 VSCode는 `LLMs-from-scratch` 기본 폴더를 열 때마다 확장 시스템에 이미 설치되어 있는지 자동으로 확인합니다.

&nbsp;

# 클라우드 리소스

이 섹션에서는 이 책에 제시된 코드를 실행하기 위한 클라우드 대안을 설명합니다.

코드는 GPU 없이 기존 노트북과 데스크탑 컴퓨터에서 검색할 수 있지만 NVIDIA GPU가 있는 클라우드 플랫폼은 특히 5~7장에서 코드를 크게 확장할 수 있습니다.

&nbsp;

## 라이트닝 스튜디오 사용

클라우드에서의 원활한 개발 환경을 사용자가 영구 환경 설정하고 클라우드 및 GPU에서 VSCode와 Jupyter Lab을 사용할 수 있는 [Lightning AI Studio](https://lightning.ai/) 플랫폼을 권장합니다.

새 Studio를 시작하면 터미널을 적용하는 다음 설정 단계를 실행하여 새로운 것을 복제하고 홍보할 수 있습니다.

```bash
git clone https://github.com/rasbt/LLMs-from-scratch.git
cd LLMs-from-scratch
pip install -r requirements.txt
```

(Google Colab과 구동 Lightning AI Studio 환경은 CPU와 GPU 시스템으로 전환할 때 번만 실행하면 됩니다.)

다음 실행을 위해 Python을 펼치거나 Jupyter Notebook으로 이동합니다. 예를 들어 5장에서 LLM을 사전 훈련하거나 6장 조정과 7장에서 받는 경우 GPU를 쉽게 연결하는 코드를 공유할 것을 권장합니다.

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/README/studio.webp" alt="1" width="700">

&nbsp;

## 구글 Colab 사용하기

클라우드에서 Google Colab 환경을 사용하려면 [https://colab.research.google.com/](https://colab.research.google.com/)로 이동하여 GitHub 메뉴에서 해당 관련 주제를 열거나 아래 그림과 같이 해당 주제를 *업로드* 필드로 끌어서 확장합니다.

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/README/colab_1.webp" alt="1" width="700">


또한 관련 관련 파일(노트북을 가져오는 데이터 세트 파일 및 .py 파일)도 Colab 환경에 업로드해야 합니다.

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/README/colab_2.webp" alt="2" width="700">


부모님과 함께 *런타임*을 선택적으로 GPU에서 코드를 플레이할 수 있습니다.

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/README/colab_3.webp" alt="3" width="700">


&nbsp;

# 질문?

질문이 있는 경우는 이 GitHub의 [토론](https://github.com/rasbt/LLMs-from-scratch/discussions)을 통해 문의하세요.
