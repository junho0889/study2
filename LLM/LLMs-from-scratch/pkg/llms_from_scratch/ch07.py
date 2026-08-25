# Copyright (c) Apache License 2.0에 따른 Sebastian Raschka(LICENSE.txt 참조).
# "처음부터 대규모 언어 모델 구축" 소스
#   - https://www.manning.com/books/build-a-large-언어-model-from-scratch
# 코드: https://github.com/rasbt/LLMs-from-scratch

import json
import os
import psutil
import requests

import torch
from tqdm import tqdm
from torch.utils.data import Dataset


def download_and_load_file(file_path, url):
    if not os.path.exists(file_path):
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        text_data = response.text
        with open(file_path, "w", encoding="utf-8") as file:
            file.write(text_data)

    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data


# 이 책은 원래 아래의 코드를 사용했습니다.
# 그러나 urllib는 이전 프로토콜 설정을 사용합니다.
# VPN을 사용하는 일부 독자에게는 문제가 발생할 수 있습니다.
# 위의 '요청' 버전이 더 강력합니다.
# 그 점에서.


# urllib 가져오기

# def download_and_load_file(file_path, url):

#     그렇지 않은 경우 os.path.exists(file_path):
#         urllib.request.urlopen(url)을 응답으로 사용:
#             text_data = response.read().decode("utf-8")
#         open(file_path, "w", 인코딩="utf-8")을 파일로 사용:
# 파일.쓰기(텍스트_데이터)

# 또 다른:
#         open(file_path, "r", 인코딩="utf-8")을 파일로 사용:
#             text_data = 파일.읽기()

#     open(file_path, "r", 인코딩="utf-8")을 파일로 사용:
#         데이터 = json.load(파일)

# 데이터 반환


def format_input(entry):
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )

    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""

    return instruction_text + input_text


class InstructionDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data

        # 텍스트 사전 토큰화
        self.encoded_texts = []
        for entry in data:
            instruction_plus_input = format_input(entry)
            response_text = f"\n\n### Response:\n{entry['output']}"
            full_text = instruction_plus_input + response_text
            self.encoded_texts.append(
                tokenizer.encode(full_text)
            )

    def __getitem__(self, index):
        return self.encoded_texts[index]

    def __len__(self):
        return len(self.data)


def custom_collate_draft_1(
    batch,
    pad_token_id=50256,
    device="cpu"
):
    # 배치에서 가장 긴 시퀀스 찾기
    # 최대 길이를 +1씩 늘리면 1개가 더 추가됩니다.
    # 아래 패딩 토큰
    batch_max_length = max(len(item)+1 for item in batch)

    # 입력 채우기 및 준비
    inputs_lst = []

    for item in batch:
        new_item = item.copy()
        # <|endoftext|> 토큰 추가
        new_item += [pad_token_id]
        # Batch_max_length로 시퀀스 채우기
        padded = (
            new_item + [pad_token_id] *
            (batch_max_length - len(new_item))
        )
        # 패딩[:-1]을 통해 추가 패딩 토큰을 제거합니다.
        # Batch_max_length의 +1 설정을 통해 추가된 것입니다.
        # (추가 패딩 토큰은 이후 코드와 관련이 있습니다)
        inputs = torch.tensor(padded[:-1])
        inputs_lst.append(inputs)

    # 입력 목록을 텐서로 변환하고 대상 장치로 전송
    inputs_tensor = torch.stack(inputs_lst).to(device)
    return inputs_tensor


def custom_collate_draft_2(
    batch,
    pad_token_id=50256,
    device="cpu"
):
    # 배치에서 가장 긴 시퀀스 찾기
    batch_max_length = max(len(item)+1 for item in batch)

    # 입력 채우기 및 준비
    inputs_lst, targets_lst = [], []

    for item in batch:
        new_item = item.copy()
        # <|endoftext|> 토큰 추가
        new_item += [pad_token_id]
        # max_length로 패드 시퀀스
        padded = (
            new_item + [pad_token_id] *
            (batch_max_length - len(new_item))
        )
        inputs = torch.tensor(padded[:-1])  # 입력의 마지막 토큰 자르기
        targets = torch.tensor(padded[1:])  # 대상에 대해 오른쪽으로 +1 이동
        inputs_lst.append(inputs)
        targets_lst.append(targets)

    # 입력 목록을 텐서로 변환하고 대상 장치로 전송
    inputs_tensor = torch.stack(inputs_lst).to(device)
    targets_tensor = torch.stack(targets_lst).to(device)
    return inputs_tensor, targets_tensor


def custom_collate_fn(
    batch,
    pad_token_id=50256,
    ignore_index=-100,
    allowed_max_length=None,
    device="cpu"
):
    # 배치에서 가장 긴 시퀀스 찾기
    batch_max_length = max(len(item)+1 for item in batch)

    # 입력 및 대상 채우기 및 준비
    inputs_lst, targets_lst = [], []

    for item in batch:
        new_item = item.copy()
        # <|endoftext|> 토큰 추가
        new_item += [pad_token_id]
        # max_length로 패드 시퀀스
        padded = (
            new_item + [pad_token_id] *
            (batch_max_length - len(new_item))
        )
        inputs = torch.tensor(padded[:-1])  # 입력의 마지막 토큰 자르기
        targets = torch.tensor(padded[1:])  # 대상에 대해 오른쪽으로 +1 이동

        # 신규: 타겟의 첫 번째 패딩 토큰을 제외한 모든 토큰을ignore_index로 교체
        mask = targets == pad_token_id
        indices = torch.nonzero(mask).squeeze()
        if indices.numel() > 1:
            targets[indices[1:]] = ignore_index

        # 새로운 기능: 선택적으로 최대 시퀀스 길이까지 자름
        if allowed_max_length is not None:
            inputs = inputs[:allowed_max_length]
            targets = targets[:allowed_max_length]

        inputs_lst.append(inputs)
        targets_lst.append(targets)

    # 입력 및 대상 목록을 텐서로 변환하고 대상 장치로 전송
    inputs_tensor = torch.stack(inputs_lst).to(device)
    targets_tensor = torch.stack(targets_lst).to(device)

    return inputs_tensor, targets_tensor


def check_if_running(process_name):
    running = False
    for proc in psutil.process_iter(["name"]):
        if process_name in proc.info["name"]:
            running = True
            break
    return running


def query_model(
    prompt,
    model="llama3",
    url="http://localhost:11434/api/chat"
):
    # 데이터 페이로드를 사전으로 생성
    data = {
        "model": model,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "options": {     # 결정론적 응답을 위해서는 아래 설정이 필요합니다.
            "seed": 123,
            "temperature": 0,
            "num_ctx": 2048
        }
    }

    # POST 요청 보내기
    with requests.post(url, json=data, stream=True, timeout=30) as r:
        r.raise_for_status()
        response_data = ""
        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            response_json = json.loads(line)
            if "message" in response_json:
                response_data += response_json["message"]["content"]

    return response_data


def generate_model_scores(json_data, json_key, model="llama3"):
    scores = []
    for entry in tqdm(json_data, desc="Scoring entries"):
        prompt = (
            f"Given the input `{format_input(entry)}` "
            f"and correct output `{entry['output']}`, "
            f"score the model response `{entry[json_key]}`"
            f" on a scale from 0 to 100, where 100 is the best score. "
            f"Respond with the integer number only."
        )
        score = query_model(prompt, model)
        try:
            scores.append(int(score))
        except ValueError:
            print(f"Could not convert score: {score}")
            continue

    return scores
