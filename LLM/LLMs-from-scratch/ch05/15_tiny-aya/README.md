# 처음부터 작은 Aya 3.35B

Tiny Aya는 3B 다양한 소형 클래스에서 "가장 확장 다국어 개방형 가변형 모델"로 옆 Cohere의 새로운 "소형" LLM입니다. ([공지 게시물](https://cohere.com/blog/cohere-labs-tiny-aya)에 따르면 Tiny Aya는 Qwen3-4B, Gemma 3 4B 및 Ministral 3 3B보다 성능이 뛰어납니다.)

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/tiny-aya/01.webp">



이는 로컬에서 실행하고 실험하기에 좋은 모델입니다. 유일한 주의 사항은 개방형 모델이지만 라이센스 조건이 상대적으로 제한되어 있으며 비상업적 사용만 허용된다는 것입니다.

그 외에도 Arya는 다양한 용도로 제공되는 3.35B 별도의 모델입니다.
개인 및 (비상업적) 연구 용도:

- [tiny-aya-base](https://huggingface.co/CohereLabs/tiny-aya-base)(기본 모델)
- [tiny-aya-global](https://huggingface.co/CohereLabs/tiny-aya-global)(언어 및 지역 관계, 노트북이 있다는 것)
- [tiny-aya-fire](https://huggingface.co/CohereLabs/tiny-aya-fire)(남아시아 언어에 최적화됨)
- [tiny-aya-water](https://huggingface.co/CohereLabs/tiny-aya-water)(유럽 및 아시아 태평양 언어에 최적화됨)
- [tiny-aya-earth](https://huggingface.co/CohereLabs/tiny-aya-earth)(서아시아 및 아프리카 언어에 최적화됨)



보다 구체적으로 모델이 최적화된 언어 목록은 다음과 같습니다.

| 지역 | 언어 | 최적화된 모델 |
| ---------------- | ------------------------------------------------------------ | --------------- |
| **아시아 태평양** | 중국어 번체, 광둥어, 베트남어, 타갈로그어, 자바어, 크메르어, 태국어, 버마어, 말레이어, 한국어, 라오스어, 인도네시아어, 중국어 간체, 일본어 | 작은-아야-물 |
| **아프리카** | 줄루어, 암하라어, 하우사어, 이그보어, 스와힐리어, 코사어, 월로프어, 쇼나, 요루바어, 나이지리아 피진어, 마다가스카르 | 작은 아야 지구 |
| **남아시아** | 텔루구어, 마라티어, 벵골어, 타밀어, 힌디어, 펀자브어, 구자라트어, 우르두어, 네팔어 | 작은 아야 불 |
| **유럽** | 카탈로니아어, 갈리시아어, 네덜란드어, 덴마크어, 핀란드어, 체코어, 포르투갈어, 프랑스어, 리투아니아어, 슬로바키아어, 바스크어, 영어, 스웨덴어, 폴란드어, 스페인어, 슬로베니아어, 우크라이나어, 그리스어, 보크몰어, 루마니아어, 세르비아어, 독일어, 이탈리아어, 러시아어, 아일랜드어, 헝가리어, 불가리아어, 크로아티아어, 에스토니아어, 라트비아어, 웨일스어 | 작은-아야-물 |
| **서아시아** | 아랍어, 몰타어, 터키어, 히브리어, 페르시아어 | 작은 아야 지구 |


측면에서 Tiny Aya는 몇 가지 장점을 제외하고 수정 사항이 포함된 스타일의 형식 변환기입니다(SwiGLU 및 Grouped Query Attention과 동일한 경우 수정해야 하는 문제).

1. **병렬 변환기.** 변환기 변환기 블록은 보호 블록으로 입력되어 주의와 MLP를 작업하는 다음 두 가지를 한 단계로차에 추가합니다. 나는 처리량을 보호하기 위해 레이어 내부의 에너지를 말하는 것을 의미합니다.

2. **슬라이딩 기능 어텐션.** Arcee Trinity 및 Olmo 3과 관련하여 3:1:글로벌을 사용합니다. 창 크기도 4096입니다. 또한 Arcee와 로그인하는 서버는 RoPE를 사용하는 반면 전체 서비스 레이어는 NoPE를 사용합니다.

3. **LayerNorm.** 대부분의 싫어하는 것은 힘이 좀 더 결합된 성능이 좋기 때문에 RMSNorm으로 이동했습니다. Tiny Aya는 LayerNorm의 수정된 버전을 사용하여 더욱 일반적인 방식을 유지하고 있습니다.



&nbsp;
## 파일

[standalone-tiny-aya.ipynb](standalone-tiny-aya.ipynb)는 Tiny Aya를 구현하고 사전 훈련된 컨텐츠를 로드하는 면형 Jupyter 노트북입니다.


대체인 [standalone-tiny-aya-plus-kvcache.ipynb](standalone-tiny-aya-plus-kv-cache.ipynb) 클라우드는 더 나은 성능을 위해 KV 캐시를 추가합니다(단, 코드 연결이 더 추가됩니다). KV 캐싱에 대해 자세히 알아보려면 [처음부터 LLM의 KV 캐시 이해 및 코딩](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms) 기사를 참조하세요.


<br>

당신은 당신에 대해 알고 있습니다. 빅고 전투고하시려면 [LLM 조작하기: DeepSeek-V3에서 Kimi K2까지: 현대 LLM 디자인 살펴보기](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison) 항목을 참조하세요.





