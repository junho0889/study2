# Copyright (c) Apache License 2.0에 따른 Sebastian Raschka(LICENSE.txt 참조).
# "처음부터 대규모 언어 모델 구축" 소스
#   - https://www.manning.com/books/build-a-large-언어-model-from-scratch
# 코드: https://github.com/rasbt/LLMs-from-scratch


import os
import urllib.request

# 수입요청
import json
import numpy as np
import tensorflow as tf
from tqdm import tqdm


def download_and_load_gpt2(model_size, models_dir):
    # 모델 크기 검증
    allowed_sizes = ("124M", "355M", "774M", "1558M")
    if model_size not in allowed_sizes:
        raise ValueError(f"Model size not in {allowed_sizes}")

    # 경로 정의
    model_dir = os.path.join(models_dir, model_size)
    base_url = "https://openaipublic.blob.core.windows.net/gpt-2/models"
    backup_base_url = "https://f001.backblazeb2.com/file/LLMs-from-scratch/gpt2"
    filenames = [
        "checkpoint", "encoder.json", "hparams.json",
        "model.ckpt.data-00000-of-00001", "model.ckpt.index",
        "model.ckpt.meta", "vocab.bpe"
    ]

    # 파일 다운로드
    os.makedirs(model_dir, exist_ok=True)
    for filename in filenames:
        file_url = os.path.join(base_url, model_size, filename)
        backup_url = os.path.join(backup_base_url, model_size, filename)
        file_path = os.path.join(model_dir, filename)
        download_file(file_url, file_path, backup_url)

    # 설정 및 매개변수 로드
    tf_ckpt_path = tf.train.latest_checkpoint(model_dir)
    settings = json.load(open(os.path.join(model_dir, "hparams.json"), "r", encoding="utf-8"))
    params = load_gpt2_params_from_tf_ckpt(tf_ckpt_path, settings)

    return settings, params


def download_file(url, destination, backup_url=None):
    def _attempt_download(download_url):
        with urllib.request.urlopen(download_url) as response:
            # 헤더에서 총 파일 크기를 가져옵니다. 없으면 기본값은 0입니다.
            file_size = int(response.headers.get("Content-Length", 0))

            # 파일이 존재하고 크기가 같은지 확인하십시오.
            if os.path.exists(destination):
                file_size_local = os.path.getsize(destination)
                if file_size == file_size_local:
                    print(f"File already exists and is up-to-date: {destination}")
                    return True  # 다시 다운로드하지 않고 성공을 나타냅니다.

            block_size = 1024  # 1킬로바이트

            # 전체 파일 크기로 진행률 표시줄 초기화
            progress_bar_description = os.path.basename(download_url)
            with tqdm(total=file_size, unit="iB", unit_scale=True, desc=progress_bar_description) as progress_bar:
                with open(destination, "wb") as file:
                    while True:
                        chunk = response.read(block_size)
                        if not chunk:
                            break
                        file.write(chunk)
                        progress_bar.update(len(chunk))
            return True

    try:
        if _attempt_download(url):
            return
    except (urllib.error.HTTPError, urllib.error.URLError):
        if backup_url is not None:
            print(f"Primary URL ({url}) failed. Attempting backup URL: {backup_url}")
            try:
                if _attempt_download(backup_url):
                    return
            except urllib.error.HTTPError:
                pass

        # 여기에 도달하면 두 시도 모두 실패합니다.
        error_message = (
            f"Failed to download from both primary URL ({url})"
            f"{' and backup URL (' + backup_url + ')' if backup_url else ''}."
            "\nCheck your internet connection or the file availability.\n"
            "For help, visit: https://github.com/rasbt/LLMs-from-scratch/discussions/273"
        )
        print(error_message)
    except Exception as e:
        print(f"An unexpected error occurred: {e}")


# `요청`을 사용하는 다른 방법
"""
def download_file(url, destination):
    # Send a GET request to download the file in streaming mode
    response = requests.get(url, stream=True)

    # 헤더에서 총 파일 크기를 가져옵니다. 없으면 기본값은 0입니다.
    file_size = int(response.headers.get("content-length", 0))

    # 파일이 존재하고 크기가 같은지 확인하십시오.
    if os.path.exists(destination):
        file_size_local = os.path.getsize(destination)
        if file_size == file_size_local:
            print(f"File already exists and is up-to-date: {destination}")
            return

    # 파일을 읽기 위한 블록 크기 정의
    block_size = 1024  # 1 Kilobyte

    # 전체 파일 크기로 진행률 표시줄 초기화
    progress_bar_description = url.split("/")[-1]  # Extract filename from URL
    with tqdm(total=file_size, unit="iB", unit_scale=True, desc=progress_bar_description) as progress_bar:
        # 바이너리 쓰기 모드로 대상 파일 열기
        with open(destination, "wb") as file:
            # 파일 데이터를 청크로 반복합니다.
            for chunk in response.iter_content(block_size):
                progress_bar.update(len(chunk))  # Update progress bar
                file.write(chunk)  # Write the chunk to the file
"""


def load_gpt2_params_from_tf_ckpt(ckpt_path, settings):
    # 각 레이어에 대해 빈 블록으로 매개변수 사전 초기화
    params = {"blocks": [{} for _ in range(settings["n_layer"])]}

    # 체크포인트의 각 변수를 반복합니다.
    for name, _ in tf.train.list_variables(ckpt_path):
        # 변수 로드 및 단일 차원 제거
        variable_array = np.squeeze(tf.train.load_variable(ckpt_path, name))

        # 변수명을 처리하여 해당 부분 추출
        variable_name_parts = name.split("/")[1:]  # 'model/' 접두사 건너뛰기

        # 변수에 대한 대상 사전 식별
        target_dict = params
        if variable_name_parts[0].startswith("h"):
            layer_number = int(variable_name_parts[0][1:])
            target_dict = params["blocks"][layer_number]

        # 중첩된 사전에 재귀적으로 액세스하거나 생성
        for key in variable_name_parts[1:-1]:
            target_dict = target_dict.setdefault(key, {})

        # 마지막 키에 변수 배열 할당
        last_key = variable_name_parts[-1]
        target_dict[last_key] = variable_array

    return params
