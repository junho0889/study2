# AWS CloudFormation 폴더: 처음부터 LLM이 포함된 Jupyter 노트북 Repo

이 CloudFormation 요약은 실행 역할과 처음부터 LLM GitHub를 사용하여 Amazon SageMaker에서 GPU 지원 Jupyter 노트북을 생성합니다.

## 기능:

1. SageMaker 노트북에 필요한 권한이 있는 IAM 역할을 생성합니다.
2. 노트북을 추가하기 하기 KMS 키와 별칭을 생성합니다.
3. 다음과 같은 노트북 인스턴스 수명 주기 구성 스크립트를 구성합니다.
- 사용자의 홈에 별도의 Miniconda 설치를 설치합니다.
- CUDA를 지원하는 TensorFlow 2.15.0 및 PyTorch 2.1.0을 사용하여 사용자 정의 Python 환경을 생성합니다.
- Jupyter Lab, Matplotlib 및 기타 차량 성능에 맞는 추가 세트를 설치합니다.
- 사용자 정의 환경을 Jupyter 페이지로 등록했습니다.
4. GPU 지원 기반, 실행 역할 및 기본 리포지토리를 포함하여 지정된 구성을 사용하여 SageMaker 노트북용 코드를 생성합니다.

## 사용 방법:

1. CloudFormation 폴더 파일(`cloudformation-template.yml`)을 다운로드합니다.
2. AWS Management Console에서 CloudFormation 서비스로 이동합니다.
3. 새 스택을 생성하고 템플릿 파일을 업로드합니다.
4. 노트북이 아닌 이름(예: "LLMsFromScratchNotebook")을 제공합니다(기본값은 LLMs-from-scratch GitHub 리포지토리임).
5. 템플릿의 매개변수를 검토하고 수락한 다음 스택을 생성합니다.
6. 그리드를 생성하려면 SageMaker 콘솔에서 SageMaker 노트북을 사용할 수 있습니다.
7. 노트북을 사용하기 위해 사전에 환경을 사용하여 처음부터 LLM 프로젝트 작업을 시작합니다.

## 핵심 사항:

- 50GB의 저장 공간을 갖춘 GPU 지원(`ml.g4dn.xlarge`) 노트북을 생성합니다.
- CUDA를 지원하여 TensorFlow 2.15.0 및 PyTorch 2.1.0을 사용하여 Miniconda 환경을 설정했습니다.
- 사용자 정의 환경은 Jupyter 브랜드로 등록되어 노트북에서 사용할 수 있습니다.
- 또한 폴더는 노트북 외부 기능을 추가하기 위해 KMS 키와 필요한 권한이 있는 IAM 역할을 생성합니다.
