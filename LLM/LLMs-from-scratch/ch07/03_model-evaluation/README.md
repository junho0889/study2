# 7장: 지침을 따르기 위한 미세 조정

이 폴더에는 모델 평가에 사용할 수 있는 유틸리티 코드가 포함되어 있습니다.



&nbsp;
## OpenAI API를 사용해 보세요


- [llm-instruction-eval-openai.ipynb](llm-instruction-eval-openai.ipynb) 노트북은 OpenAI의 GPT-4를 사용하여 추출하여 조정 모델에서 생성된 신호를 평가합니다. Next 형식의 JSON 파일과 함께 작동합니다.

```python
{
    "instruction": "What is the atomic number of helium?",
    "input": "",
    "output": "The atomic number of helium is 2.",               # <-- The target given in the test set
    "model 1 response": "\nThe atomic number of helium is 2.0.", # <-- Response by an LLM
    "model 2 response": "\nThe atomic number of helium is 3."    # <-- Response by a 2nd LLM
},
```

&nbsp;
## Ollama를 사용시 보안을 알려드립니다.

- [llm-instruction-eval-ollama.ipynb](llm-instruction-eval-ollama.ipynb) 노트북은 Ollama를 통해 다운로드된 Llama 3 모델을 활용하여 위 노트북에 대한 대안을 제공합니다.