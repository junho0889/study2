# Copyright (c) Apache License 2.0에 따른 Sebastian Raschka(LICENSE.txt 참조).
# "처음부터 대규모 언어 모델 구축" 소스
#   - https://www.manning.com/books/build-a-large-언어-model-from-scratch
# 코드: https://github.com/rasbt/LLMs-from-scratch

from .ch05 import calc_loss_batch, evaluate_model, generate_and_print_sample

import math
import torch


def find_highest_gradient(model):
    max_grad = None
    for param in model.parameters():
        if param.grad is not None:
            grad_values = param.grad.data.flatten()
            max_grad_param = grad_values.max()
            if max_grad is None or max_grad_param > max_grad:
                max_grad = max_grad_param
    return max_grad


def train_model(model, train_loader, val_loader, optimizer, device,
                n_epochs, eval_freq, eval_iter, start_context, tokenizer,
                warmup_steps, initial_lr=3e-05, min_lr=1e-6, orig_book_version=False):

    train_losses, val_losses, track_tokens_seen, track_lrs = [], [], [], []
    tokens_seen, global_step = 0, -1

    # 옵티마이저에서 최대 학습률을 검색합니다.
    peak_lr = optimizer.param_groups[0]["lr"]

    # 훈련 과정의 총 반복 횟수를 계산합니다.
    total_training_steps = len(train_loader) * n_epochs

    # 준비 단계 동안 학습률 증가분을 계산합니다.
    lr_increment = (peak_lr - initial_lr) / warmup_steps

    for epoch in range(n_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            global_step += 1

            # 현재 단계(준비 또는 코사인 어닐링)를 기반으로 학습률을 조정합니다.
            if global_step < warmup_steps:
                # 선형 워밍업
                lr = initial_lr + global_step * lr_increment
            else:
                # 워밍업 후 코사인 어닐링
                progress = ((global_step - warmup_steps) /
                            (total_training_steps - warmup_steps))
                lr = min_lr + (peak_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))

            # 계산된 학습률을 옵티마이저에 적용
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr
            track_lrs.append(lr)  # 현재 학습률 저장

            # 손실 계산 및 역전파
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()

            # 그라디언트 폭발을 방지하려면 준비 단계 후에 그라디언트 클리핑을 적용하세요.
            if orig_book_version:
                if global_step > warmup_steps:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            else:
                if global_step >= warmup_steps:  # 책은 원래 global_step > Warmup_steps를 사용하여 준비 후 클리핑 단계를 건너뛰었습니다.
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            tokens_seen += input_batch.numel()

            # 훈련 및 검증 세트에서 모델을 주기적으로 평가합니다.
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader,
                    device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                # 현재 손실을 인쇄하세요.
                print(f"Ep {epoch+1} (Iter {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, "
                      f"Val loss {val_loss:.3f}")

        # 진행 상황을 모니터링하기 위해 모델에서 샘플을 생성하고 인쇄합니다.
        generate_and_print_sample(
            model, tokenizer, device, start_context
        )

    return train_losses, val_losses, track_tokens_seen, track_lrs
