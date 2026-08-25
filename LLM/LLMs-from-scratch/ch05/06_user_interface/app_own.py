# Copyright (c) Apache License 2.0에 따른 Sebastian Raschka(LICENSE.txt 참조).
# "처음부터 대규모 언어 모델 구축" 소스
#   - https://www.manning.com/books/build-a-large-언어-model-from-scratch
# 코드: https://github.com/rasbt/LLMs-from-scratch

from pathlib import Path
import sys

import tiktoken
import torch
import chainlit

# llms_from_scratch 설치 지침은 다음을 참조하세요.
# https://github.com/rasbt/LLMs-from-scratch/tree/main/pkg
from llms_from_scratch.ch04 import GPTModel
from llms_from_scratch.ch05 import (
    generate,
    text_to_token_ids,
    token_ids_to_text,
)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_model_and_tokenizer():
    """
    Code to load a GPT-2 model with pretrained weights generated in chapter 5.
    This requires that you run the code in chapter 5 first, which generates the necessary model.pth file.
    """

    GPT_CONFIG_124M = {
        "vocab_size": 50257,    # 어휘 크기
        "context_length": 256,  # 단축된 컨텍스트 길이(원본: 1024)
        "emb_dim": 768,         # 임베딩 차원
        "n_heads": 12,          # 주의 헤드 수
        "n_layers": 12,         # 레이어 수
        "drop_rate": 0.1,       # 탈락률
        "qkv_bias": False       # 쿼리-키-값 편향
    }

    tokenizer = tiktoken.get_encoding("gpt2")

    model_path = Path("..") / "01_main-chapter-code" / "model.pth"
    if not model_path.exists():
        print(f"Could not find the {model_path} file. Please run the chapter 5 code (ch05.ipynb) to generate the model.pth file.")
        sys.exit()

    checkpoint = torch.load(model_path, weights_only=True)
    model = GPTModel(GPT_CONFIG_124M)
    model.load_state_dict(checkpoint)
    model.to(device)

    return tokenizer, model, GPT_CONFIG_124M


# 아래 체인릿 기능에 필요한 토크나이저 및 모델 파일을 얻습니다.
tokenizer, model, model_config = get_model_and_tokenizer()


@chainlit.on_message
async def main(message: chainlit.Message):
    """
    The main Chainlit function.
    """
    token_ids = generate(  # 함수는 이미 내부적으로 `with torch.no_grad()`를 사용하고 있습니다.
        model=model,
        idx=text_to_token_ids(message.content, tokenizer).to(device),  # 사용자 텍스트는 `message.content`를 통해 제공됩니다.
        max_new_tokens=50,
        context_size=model_config["context_length"],
        top_k=1,
        temperature=0.0
    )

    text = token_ids_to_text(token_ids, tokenizer)

    await chainlit.Message(
        content=f"{text}",  # 이는 인터페이스에 대한 모델 응답을 반환합니다.
    ).send()
