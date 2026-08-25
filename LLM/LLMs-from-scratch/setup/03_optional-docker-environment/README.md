# 도커 환경 설정 가이드

프로젝트의 확장 성능 구성을 선호하는 개발 설정을 선호한다면 Docker를 사용하는 것이 매우 솔루션입니다. 이 접근 방식을 사용하면 소프트웨어와 모듈을 수동으로 표시해야 하며, 개발 환경이 여기에 포함됩니다.

이 가이드는 [../01_Optional-python-setup-preferences](../01_ional-python-setup-preferences) 및 [../02_installing-python-libraries](../02_installing-python-libraries)에 설명된 conda 방식을 사용하는 것보다 이 책에 대한 Docker 환경을 설정하는 상태를 안내합니다.

<br>

## 도커 다운로드 및 설치

Docker를 시작하기 가장 쉬운 방법은 관련 플랫폼에 맞는 [Docker Desktop](https://docs.docker.com/desktop/)을 설치하는 것입니다.

Linux(Ubuntu) 사용자는 대신 [Docker 엔진](https://docs.docker.com/engine/install/ubuntu/)을 설치하고 [설치 후](https://docs.docker.com/engine/install/linux-postinstall/) 측면을 멀리하는 것이 아닙니다.

<br>

## Visual Studio Code에서 Docker DevContainer 사용

Docker DevContainer 또는 개발은 개발자가 Docker 컨테이너를 완전한 개발 환경으로 사용할 수 있는 컨테이너 도구입니다. 이 접근 방식을 통해 사용자는 외부 시스템 설정에 성공하지 않고 환경 개발을 신속하게 시작할 수 있습니다.

DevContainer는 다른 IDE와도 작동하지만 DevContainer 작업에는 일반적으로 사용되는 IDE/편집기 Visual Studio Code(VS Code)입니다. 아래 가이드에서는 VS Code 컨텍스트 내에서 이 책의 DevContainer를 사용하는 방법을 설명하지만 사용자가 PyCharm에도 적용해야 합니다. 없어신분은 [설치](https://code.visualstudio.com/download)하여 사용하세요.

1. 이 GitHub 리포지토리와 `cd`을 프로젝트 제한에 복제합니다.

```bash
git clone https://github.com/rasbt/LLMs-from-scratch.git
cd LLMs-from-scratch
```

2. `.devcontainer`폴더를 `setup/03_optional-docker-environment/`에서 현재(프로젝트로)로 이동합니다.

```bash
mv setup/03_optional-docker-environment/.devcontainer ./
```

3. Docker Desktop에서 **_desktop-linux_ builder**가 실행 중이고 Docker 컨테이너를 작성하는 데 사용하기 확인합니다(_Docker Desktop_ -> _Change settings_ -> _Builders_ -> _desktop-linux_ -> __..._ -> _Use_ 참조).

4. [CUDA 지원 GPU](https://developer.nvidia.com/cuda-gpus)가 있는 경우 훈련 및 불안정한 속도를 즐길 수 있습니다.

4.1 [여기](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html#installing-with-apt)에 설명된 대로 **NVIDIA Container Toolkit**을 설치합니다. NVIDIA 툴킷은 [여기](https://docs.nvidia.com/cuda/wsl-user-guide/index.html#nvidia-compute-software-support-on-wsl-2)에 지원해야 합니다.

4.2 Docker 엔진 데몬 구성에 적합하게 _nvidia_를 추가합니다(_Docker Desktop_ -> _설정 변경_ -> _Docker 엔진_참조). 구성에 다음 줄을 추가하세요.

    ```json
    "runtimes": {
        "nvidia": {
        "path": "nvidia-container-runtime",
        "runtimeArgs": []
    ```

예를 들어 전체 Docker 엔진 데몬 구성 json 코드는 다음과 같습니다.

    ```json
    {
      "builder": {
        "gc": {
          "defaultKeepStorage": "20GB",
          "enabled": true
        }
      },
      "experimental": false,
      "runtimes": {
        "nvidia": {
          "path": "nvidia-container-runtime",
          "runtimeArgs": []
        }
      }
    }
    ```

Docker Desktop을 다시 시작하세요.

5. 터미널에 `code .`을 입력하여 VS Code에서 프로젝트를 작성합니다. 또는 VS Code를 시작하고 UI에서 열 프로젝트를 별도로 선택할 수 있습니다.

6. 왼쪽 VS Code _Extensions_ 메뉴에서 **원격 개발** 확장을 설치합니다.

7. DevContainer를 제출합니다.

`.devcontainer` 폴더는 기본적으로 `LLMs-from-scratch`미야에 폴더가 있는 설정에 따라 OS에서 표시할 수 없습니다.) VS Code는 자동으로 있음을 감지하고 개발자 컨테이너에서 프로젝트의 열지 여부를 묻습니다. 그렇지 않은 경우 `Ctrl + Shift + P`을 세션형 형광등을 삽입하지 않습니다. `dev containers`을 입력하기 시작하면 모든 DevContainer 관련 옵션 목록이 표시됩니다.


&nbsp;
> ⚠️ **루트로 실행 시 참고사항**
>
> 기본적으로 DevContainer는 *루트 사용자*로 실행됩니다. 보안은 일반적으로 지원하기 때문에 이 책의 설정을 보호하기 위해 모든 필수 보안 컨테이너 내부에는 구성이 사용되어야 합니다.
>
> 내부 내부에서 Jupyter Lab을 수동으로 시작하려고 하면 다음과 같은 오류가 발생할 수 있습니다.
>
> ```배시
> 요구사항을 실행하는 것은 권장사항이 아닙니다. 선택하세요 --뿌리를 허용하는 방법을 사용하세요.
> ```
>
> 이 경우 다음을 실행할 수 있습니다.
>
> ```배시
> uv 실행 jupyter lab --allow-root
> ```
>
> - Jupyter 확장과 함께 VS Code를 사용하는 경우 일반적으로 Jupyter Lab을 수동으로 사용할 필요가 없습니다. 확장 프로그램을 통해 노트북이 열리면 즉시 작동됩니다.
> - 더 넓은 범위의 보안을 선호하는 일반 사용자는 `.devcontainer.json`을 확장하여 사용자에게 접근할 수 있지만 추가 구성이 필요하며 대부분의 사용자 사용에는 필요하지 않습니다.



8. **컨테이너에서 다시 열기**를 선택합니다.

이제 Docker는 이전에 빌드되지 않은 경우 `.devcontainer`에 지정된 Docker 이미지를 빌드하는 프레임워크를 시작하거나 이미지를 사용할 수 있는 이미지를 가져오는 것이 가능합니다.

전체 프로세스는 자동화 시스템 및 인터넷 속도에 따라 몇 분 정도 될 수 있습니다. VS Code의 오른쪽 하단에 있는 "개발 컨테이너 시작(로그 표시)"을 선택하여 현재 빌드 진행 상황을 확인하세요.

최종적으로 VS Code는 자동으로 연결하고 새로 생성된 Docker 개발 환경에서 프로젝트를 다시 컨테이너화합니다. 추가 내부 시스템에서 실행되는 코드를 작성하고 실행하는 것처럼 Docker는 블록 체인에 대해 일관된 이점을 제공합니다.

&nbsp;
> **경고:**
> 빌드 프레임워크가 해당 오류가 발생하는 경우 컴퓨터와 호환되는 GPU가 없어 NVIDIA 컨테이너 툴킷을 지원하지 않을 수 있습니다. 이 `devcontainer.json` 파일을 편집하여 `"runArgs": ["--runtime=nvidia", "--gpus=all"],` 줄을 제거하고 "개발자 컨테이너를 다시 보내는 경우" 절차를 다시 실행하세요.

9. 끝났습니다.

이미지를 가져와 빌드한 후에는 모든 패키지가 설치된 컨테이너 내부에 프로젝트를 마운트하고 개발 준비를 해야 합니다.

<br>

## Docker 이미지 제거

다음은 Docker 컨테이너 및 이미지를 더 이상 사용하지 않는 경우 제거하는 방법에 대한 지침입니다. 이 프로세스는 시스템에서 Docker 자체를 제거하는 것이 아니라 프로젝트별 Docker 아티팩트를 정리합니다.

1. 모든 Docker 이미지를 포함하여 DevContainer와 연결된 이미지를 찾습니다.

```bash
docker image ls
```

2. Docker 이미지를 사용하여 이미지 ID 또는 이름을 제거합니다.

```bash
docker image rm [IMAGE_ID_OR_NAME]
```

<br>

## 도커 제거

Docker가 자신에게 적합하지 않은 부분을 제거하려는 특정 항목에 대해 간략하게 설명하는 공식 [여기](https://docs.docker.com/desktop/uninstall/)를 참조하세요.
