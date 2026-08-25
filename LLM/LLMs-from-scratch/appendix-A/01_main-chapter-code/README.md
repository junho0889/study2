# 부록 A: PyTorch 소개

### 메인 챕터 코드

- [code-part1.ipynb](code-part1.ipynb)에는 A.1~A.8 섹션이 모두 포함되어 있습니다.
- [code-part2.ipynb](code-part2.ipynb)에는 장에 모든 섹션 A.9 GPU 코드가 포함되어 있습니다.
- [DDP-script.py](DDP-script.py)에는 복제된 GPU 사용을 표시하는 기능이 포함되어 있습니다(Jupyter 노트북은 단일 GPU만 지원하기 때문에 펼쳐져 있습니다). `python DDP-script.py`으로 계속해서 볼 수 있습니다. 컴퓨터에 GPU가 2이면 `CUDA_VISIBLE_DEVIVES=0,1 python DDP-script.py`으로 실행하세요.
- [exercise-solutions.ipynb](exercise-solutions.ipynb)에는 이 장의 활동 솔루션이 포함되어 있습니다.

### 옵션 코드

- [DDP-script-torchrun.py](DDP-script-torchrun.py)는 `multiprocessing.spawn`을 통해 여러 프레임을 직접 생성하고 관리하는 대신 PyTorch `torchrun`뭉치를 통해 실행되는 `DDP-script.py`를 유지하는 버전입니다. `torchrun` 사용자는 조정 가능한 유연한 기능을 포함하고 있기 때문에 처리로 설정 프로세스를 부분적으로 수용하는 이점이 있습니다. `torchrun --nproc_per_node=2 DDP-script-torchrun.py`을 통해 이 펼쳐져 있는 내용을 볼 수 있습니다.
