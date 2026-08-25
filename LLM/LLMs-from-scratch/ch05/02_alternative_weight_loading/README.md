# 사전 훈련된 가중치를 로드하는 다른 접근 방식

이 폴더에는 OpenAI를 사용하지 않고 사용할 수 없는 경우에만 로드 활동이 포함됩니다.

- [weight-loading-pytorch.ipynb](weight-loading-pytorch.ipynb): (권장) 원본 TensorFlow 액션을 변환하여 생성한 PyTorch 상태 dict에서 접속을 로드하는 코드가 포함되어 있습니다.

- [weight-loading-hf-transformers.ipynb](weight-loading-hf-transformers.ipynb): `transformers`캘리를 통해 Hugging Face Model Hub에서 쌍을 로드하는 코드가 포함되어 있습니다.

- [weight-loading-hf-safetensors.ipynb](weight-loading-hf-safetensors.ipynb): `safetensors`스포츠를 ​​통해 Hugging Face Model Hub에서 포옹을 직접 로드하는 코드가 포함되어 있습니다(Hugging Face 변환기의 추가화주기).