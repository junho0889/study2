# Copyright (c) Apache License 2.0에 따른 Sebastian Raschka(LICENSE.txt 참조).
# "처음부터 대규모 언어 모델 구축" 소스
#   - https://www.manning.com/books/build-a-large-언어-model-from-scratch
# 코드: https://github.com/rasbt/LLMs-from-scratch
#
# 이 파일은 지금까지 다룬 모든 관련 코드를 수집합니다.
# 2~4장 전반에 걸쳐.
# 이 파일은 독립형 스크립트로 실행될 수 있습니다.

import torch


#####################################
# 제5장
#####################################
def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text)
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)  # 배치 차원 추가
    return encoded_tensor


def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0)  # 배치 차원 제거
    return tokenizer.decode(flat.tolist())


def generate(model, idx, max_new_tokens, context_size, temperature=0.0, top_k=None, eos_id=None):

    # For 루프는 이전과 동일합니다. 로짓을 가져오고 마지막 단계에만 집중합니다.
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]

        # 신규: top_k 샘플링으로 로짓 필터링
        if top_k is not None:
            # top_k 값만 유지
            top_logits, _ = torch.topk(logits, top_k)
            min_val = top_logits[:, -1]
            logits = torch.where(logits < min_val, torch.tensor(float("-inf")).to(logits.device), logits)

        # 신규: 온도 스케일링 적용
        if temperature > 0.0:
            logits = logits / temperature

            # 새로운 내용(책에는 없음): mps 장치에서 동일한 결과를 얻기 위한 수치적 안정성 팁
            # 소프트맥스 전에 행별 최대값 빼기
            logits = logits - logits.max(dim=-1, keepdim=True).values

            # 소프트맥스를 적용하여 확률 구하기
            probs = torch.softmax(logits, dim=-1)  # (배치_크기, 컨텍스트_len)

            # 배포판 샘플
            idx_next = torch.multinomial(probs, num_samples=1)  # (배치_크기, 1)

        # 그렇지 않으면 이전과 동일: 가장 높은 로지트 값을 가진 어휘 항목의 idx를 얻습니다.
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)  # (배치_크기, 1)

        if idx_next == eos_id:  # 시퀀스 끝 토큰이 발견되고 eos_id가 지정된 경우 조기 생성을 중지합니다.
            break

        # 이전과 동일: 실행 중인 시퀀스에 샘플링된 인덱스를 추가합니다.
        idx = torch.cat((idx, idx_next), dim=1)  # (배치_크기, num_tokens+1)

    return idx
