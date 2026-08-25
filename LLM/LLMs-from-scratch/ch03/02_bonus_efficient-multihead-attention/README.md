# 보다 효율적인 Multi-Head Attention 구현

- [mha-implementations.ipynb](mha-implementations.ipynb)는 다중 헤드 어텐션의 다양한 구현을 포함하고 비교합니다.



### 요약

아래 그림은 성능 벤치마크를 요약한 것입니다(낮을수록 좋음).


&nbsp;
#### 정방향 패스만

<a href="mha-implementations.ipynb"><img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/mha-benchmark/1_forward-only.webp?1" width="500px"></a>

&nbsp;
#### 정방향 및 역방향 패스

<a href="mha-implementations.ipynb"><img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/mha-benchmark/2_forward-and-backward.webp?1" width="500px"></a>

&nbsp;
#### 컴파일 후 정방향 및 역방향 전달

<a href="mha-implementations.ipynb"><img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/mha-benchmark/3_forward-and-backward-compiled.webp?1" width="500px"></a>

