# 이 책을 사용하는 Python 클러스터 및 라이브러리 설치

이 문서에서는 Python 버전 및 보안을 다시 확인하는 방법에 대한 자세한 정보를 제공합니다. (Python 및 Python 설치에 대한 자세한 내용은 [../01_ional-python-setup-preferences](../01_ional-python-setup-preferences) 폴더를 참조하세요.)

이 책에는 [여기](https://github.com/rasbt/LLMs-from-scratch/blob/main/requirements.txt)에 다음 라이브러리를 사용했습니다. 이러한 버전의 업데이트 버전과 호환될 가능성이 높습니다. 버그 코드에 문제가 있는 경우 해당 버전을 보호할 수 있습니다.



> **참고:**
> [옵션 1: uv 사용](../01_ional-python-setup-preferences/README.md)에 설명이 있으면 `uv`을 사용하는 경우 아래에서 `uv pip`을 통해 `pip`이 할 수 없습니다. 예를 들어 `pip install -r requirements.txt`은 `uv pip install -r requirements.txt`이입니다.



이러한 요구 사항을 가장 유용하게 사용하려면 이 제한 사항에 있는 `requirements.txt` 파일을 사용하고 다음 분야를 조사할 수 있습니다.

```bash
pip install -r requirements.txt
```

또는 다음과 같이 GitHub URL을 통해 표시할 수 있습니다.

```bash
pip install -r https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/requirements.txt
```


그런 다음 설치가 완료된 후 다음을 사용하여 모든 패키지가 설치되어 있고 최신 상태인지 확인하십시오.

```bash
python python_environment_check.py
```

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/02_installing-python-libraries/check_1.jpg" width="600px">

또한 JupyterLab의 버전에 대해서는 `python_environment_check.ipynb`을 실행하는 것을 확인하는 것으로 구성되었습니다. 따라서 이상적으로 결과를 얻을 수 있습니다.

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/02_installing-python-libraries/check_2.jpg" width="500px">

다음 문제가 표시되면 JupyterLab 연결이 잘못된 Conda 환경에 연결될 가능성이 높습니다.

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/02_installing-python-libraries/jupyter-issues.jpg" width="450px">

이 경우 `watermark`을 사용하여 `--conda` 명칭을 사용함으로써 올바른 conda 환경에서 JupyterLab을 지지할 수 있도록 할 수 있습니다.

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/02_installing-python-libraries/watermark.jpg" width="350px">


&nbsp;
## PyTorch 설치

PyTorch는 pip를 사용하여 다른 Python 하우징과 동일하게 표시될 수 있습니다. 예를 들어:

```bash
pip install torch
```

그러나 PyTorch는 CPU 및 GPU 호환을 통해 전체 내부 공간에 위치 추가 설정 및 설명이 있을 수 있습니다(자세한 내용 책은 *A.1.3 PyTorch 설치* 참조).

또한 공식 PyTorch 웹사이트 [https://pytorch.org](https://pytorch.org)에서 가이드 메뉴를 추천해 드립니다.

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/02_installing-python-libraries/pytorch-installer.jpg" width="600px">

<br>

---




질문이요? [토론 카운터](https://github.com/rasbt/LLMs-from-scratch/discussions)를 통해 보내드립니다.
