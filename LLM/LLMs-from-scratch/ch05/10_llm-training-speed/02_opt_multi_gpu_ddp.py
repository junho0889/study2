# Copyright (c) Apache License 2.0에 따른 Sebastian Raschka(LICENSE.txt 참조).
# "처음부터 대규모 언어 모델 구축" 소스
#   - https://www.manning.com/books/build-a-large-언어-model-from-scratch
# 코드: https://github.com/rasbt/LLMs-from-scratch


import os
import time

import matplotlib.pyplot as plt
import requests
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import tiktoken

# 새로운 수입품(부록 A 참조):
import platform
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group


# NEW: 분산 프로세스 그룹을 초기화하는 기능(프로세스 1개/GPU)
# 이를 통해 프로세스 간의 통신이 가능해집니다.
# (부록 A 참조):
def ddp_setup(rank, world_size):
    """
    Arguments:
        rank: a unique process ID
        world_size: total number of processes in the group
    """
    # torchrun에서 아직 정의하지 않은 경우에만 MASTER_ADDR 및 MASTER_PORT를 설정하세요.
    if "MASTER_ADDR" not in os.environ:
        os.environ["MASTER_ADDR"] = "localhost"
    if "MASTER_PORT" not in os.environ:
        os.environ["MASTER_PORT"] = "12345"

    # 프로세스 그룹 초기화
    if platform.system() == "Windows":
        # Windows용 PyTorch는 지원되지 않으므로 libuv를 비활성화합니다.
        os.environ["USE_LIBUV"] = "0"
        # Windows 사용자는 백엔드로 "nccl" 대신 "gloo"를 사용해야 할 수 있습니다.
        # gloo: 페이스북 집단 커뮤니케이션 라이브러리
        init_process_group(backend="gloo", rank=rank, world_size=world_size)
    else:
        # nccl: NVIDIA 집단 커뮤니케이션 라이브러리
        init_process_group(backend="nccl", rank=rank, world_size=world_size)

    torch.cuda.set_device(rank)


#####################################
# 제2장
#####################################


class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        # 전체 텍스트를 토큰화
        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})

        # 슬라이딩 창을 사용하여 책을 max_length의 겹치는 시퀀스로 묶습니다.
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1: i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


# NEW: shuffle=False로 설정하고 샘플러를 사용하도록 수정
# (부록 A 참조):
def create_dataloader_v1(txt, batch_size=4, max_length=256,
                         stride=128, drop_last=True, num_workers=0):
    # 토크나이저 초기화
    tokenizer = tiktoken.get_encoding("gpt2")

    # 데이터 세트 만들기
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)

    # 데이터로더 생성
    dataloader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=False,  # 신규: 아래의 DistributedSampler로 인해 거짓입니다.
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=True,
        # 새로운 기능: 샘플을 겹치지 않고 GPU 전체에서 청크 배치:
        sampler=DistributedSampler(dataset)  # 새로운
    )
    return dataloader


#####################################
# 제3장
#####################################
class PyTorchMultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, num_heads, dropout=0.0, qkv_bias=False):
        super().__init__()

        assert d_out % num_heads == 0, "d_out is indivisible by num_heads"

        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.d_out = d_out

        self.qkv = nn.Linear(d_in, 3 * d_out, bias=qkv_bias)
        self.proj = nn.Linear(d_out, d_out)
        self.dropout = dropout

    def forward(self, x):
        batch_size, num_tokens, embed_dim = x.shape

        # (b, num_tokens, embed_dim) --> (b, num_tokens, 3 * embed_dim)
        qkv = self.qkv(x)

        # (b, num_tokens, 3 * embed_dim) --> (b, num_tokens, 3, num_heads, head_dim)
        qkv = qkv.view(batch_size, num_tokens, 3, self.num_heads, self.head_dim)

        # (b, num_tokens, 3, num_heads, head_dim) --> (3, b, num_heads, num_tokens, head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)

        # (3, b, num_heads, num_tokens, head_dim) -> 3회 (b, num_heads, num_tokens, head_dim)
        queries, keys, values = qkv

        use_dropout = 0. if not self.training else self.dropout

        context_vec = nn.functional.scaled_dot_product_attention(
            queries, keys, values, attn_mask=None, dropout_p=use_dropout, is_causal=True)

        # self.d_out = self.num_heads * self.head_dim인 헤드 결합
        context_vec = context_vec.transpose(1, 2).contiguous().view(batch_size, num_tokens, self.d_out)

        context_vec = self.proj(context_vec)

        return context_vec


#####################################
# 제4장
#####################################


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = PyTorchMultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"])
        self.ff = FeedForward(cfg)
        self.norm1 = nn.LayerNorm(cfg["emb_dim"])
        self.norm2 = nn.LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        # 주의 차단 바로가기 연결
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)   # 형태 [batch_size, num_tokens, emb_size]
        x = self.drop_shortcut(x)
        x = x + shortcut  # 원래 입력을 다시 추가하세요.

        # 피드포워드 블록에 대한 바로가기 연결
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut  # 원래 입력을 다시 추가하세요.

        return x


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])

        self.final_norm = nn.LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds  # 형태 [batch_size, num_tokens, emb_size]
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits


def generate_text_simple(model, idx, max_new_tokens, context_size):
    # idx는 현재 컨텍스트에서 인덱스의 (B, T) 배열입니다.
    for _ in range(max_new_tokens):

        # 지원되는 컨텍스트 크기를 초과하는 경우 현재 컨텍스트 자르기
        # 예를 들어 LLM이 5개의 토큰만 지원하고 컨텍스트 크기가 10인 경우
        # 그런 다음 마지막 5개 토큰만 컨텍스트로 사용됩니다.
        idx_cond = idx[:, -context_size:]

        # 예측을 받아보세요
        with torch.no_grad():
            logits = model(idx_cond)

        # 마지막 시간 단계에만 집중
        # (배치, n_token, vocab_size)는 (배치, vocab_size)가 됩니다.
        logits = logits[:, -1, :]

        # 로지트 값이 가장 높은 어휘 항목의 idx를 가져옵니다.
        idx_next = torch.argmax(logits, dim=-1, keepdim=True)  # (배치, 1)

        # 실행 중인 시퀀스에 샘플링된 인덱스 추가
        idx = torch.cat((idx, idx_next), dim=1)  # (배치, n_tokens+1)

    return idx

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


def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.flatten())
    return loss


def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break
    return total_loss / num_batches


def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss


def generate_and_print_sample(model, device, start_context):
    model.eval()

    # 신규: DDP에 맞게 수정
    context_size = model.module.pos_emb.weight.shape[0] if isinstance(model, DDP) else model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(start_context, tiktoken.get_encoding("gpt2")).to(device)
    with torch.no_grad():
        token_ids = generate_text_simple(
            model=model, idx=encoded,
            max_new_tokens=50, context_size=context_size
        )
        decoded_text = token_ids_to_text(token_ids, tiktoken.get_encoding("gpt2"))
        print(decoded_text.replace("\n", " "))  # 컴팩트한 인쇄 형식
    model.train()


def train_model_simple_with_timing(model, train_loader, val_loader, optimizer, device,
                                   num_epochs, eval_freq, eval_iter, start_context):
    train_losses, val_losses, track_tokens = [], [], []
    total_tokens, global_step, last_tokens = 0, -1, 0

    # NEW: 현재 순위 결정(배포되지 않은 경우 기본값은 0)
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    # world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1

    # 누적 평균 토큰/초에 대한 변수
    cumulative_tokens, cumulative_time = 0.0, 0.0

    # CUDA 관련 타이밍 설정
    use_cuda = device.type == "cuda"
    if use_cuda:
        t_start = torch.cuda.Event(enable_timing=True)
        t_end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()  # 모든 이전 CUDA 작업이 완료되었는지 확인하세요.
        t_start.record()          # 첫 번째 간격으로 타이머를 시작합니다.
    else:
        t0 = time.time()          # 첫 번째 간격으로 타이머를 시작합니다.

    # 주요 훈련 루프
    for epoch in range(num_epochs):
        # 새로운 기능: DistributedSampler에 대한 에포크를 설정하여 각 프로세스가 고유한 셔플 순서를 얻습니다.
        if isinstance(train_loader.sampler, DistributedSampler):
            train_loader.sampler.set_epoch(epoch)

        model.train()
        for inp_batch, tgt_batch in train_loader:
            optimizer.zero_grad()
            global_step += 1

            # 전진 및 후진 패스
            loss = calc_loss_batch(inp_batch, tgt_batch, model, device)
            loss.backward()
            optimizer.step()

            total_tokens += inp_batch.numel()

            # 평가 간격마다 경과 시간과 초당 토큰을 측정합니다.
            if global_step % eval_freq == 0:
                # 현재 간격의 종료 시간
                if use_cuda:
                    t_end.record()
                    torch.cuda.synchronize()  # 모든 CUDA 작업이 완료될 때까지 기다립니다.
                    elapsed = t_start.elapsed_time(t_end) / 1000  # 밀리초를 초로 변환
                    t_start.record()  # 다음 간격으로 타이머 재설정
                else:
                    elapsed = time.time() - t0
                    t0 = time.time()  # 다음 간격으로 타이머 재설정

                # 이 간격 동안 처리된 로컬 토큰을 계산합니다.
                local_interval = total_tokens - last_tokens
                last_tokens = total_tokens

                # 모든 장치에서 처리된 토큰을 집계합니다.
                local_tensor = torch.tensor([local_interval], device=device, dtype=torch.float)
                global_tensor = local_tensor.clone()
                torch.distributed.all_reduce(global_tensor, op=torch.distributed.ReduceOp.SUM)
                global_interval = global_tensor.item()

                # 이 간격 동안 초당 글로벌 토큰
                global_tps = global_interval / elapsed if elapsed > 0 else 0

                # 누적 토큰(로컬) 업데이트 및 전 세계적으로 집계
                cumulative_tokens += local_interval
                local_cum_tensor = torch.tensor([cumulative_tokens], device=device, dtype=torch.float)
                global_cum_tensor = local_cum_tensor.clone()
                torch.distributed.all_reduce(global_cum_tensor, op=torch.distributed.ReduceOp.SUM)
                global_cumulative_tokens = global_cum_tensor.item()
                cumulative_time += elapsed
                global_avg_tps = global_cumulative_tokens / cumulative_time if cumulative_time > 0 else 0

                # 모델 성능 평가(오버헤드가 추가될 수 있음)
                train_loss, val_loss = evaluate_model(model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens.append(total_tokens)

                # NEW: GPU당 한 번만 로그를 인쇄합니다(랭크 0 GPU 선택).
                if rank == 0:
                    print(f"Ep {epoch+1}, Step {global_step:06d}, "
                          f"Train: {train_loss:.3f}, Val: {val_loss:.3f}, "
                          f"Step tok/sec: {round(global_tps)}, Global avg tok/sec: {round(global_avg_tps)}")

        # NEW 순위 0만 생성된 샘플 및 메모리 사용량 통계를 인쇄합니다.
        if rank == 0 and epoch % 5 == 0:
            generate_and_print_sample(model, device, start_context)

            # 메모리 통계
            if torch.cuda.is_available():
                current_device = torch.cuda.current_device()
                allocated = torch.cuda.memory_allocated(current_device) / 1024**3  # GB로 변환
                reserved = torch.cuda.memory_reserved(current_device) / 1024**3    # GB로 변환

                print(f"\nAllocated memory: {allocated:.4f} GB")
                print(f"Reserved memory: {reserved:.4f} GB\n")

    return train_losses, val_losses, track_tokens


def plot_losses(epochs_seen, tokens_seen, train_losses, val_losses):
    fig, ax1 = plt.subplots()

    # 시대에 따른 훈련 및 검증 손실 플롯
    ax1.plot(epochs_seen, train_losses, label="Training loss")
    ax1.plot(epochs_seen, val_losses, linestyle="-.", label="Validation loss")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")

    # 표시된 토큰에 대한 두 번째 x축을 만듭니다.
    ax2 = ax1.twiny()  # 동일한 y축을 공유하는 두 번째 x축을 만듭니다.
    ax2.plot(tokens_seen, train_losses, alpha=0)  # 눈금 정렬을 위한 보이지 않는 플롯
    ax2.set_xlabel("Tokens seen")

    fig.tight_layout()  # 레이아웃을 조정하여 공간 확보
    # plt.show()


#####################################
# 주요 함수 호출
#####################################

# 신규: 순위 및 world_size 추가
def main(gpt_config, settings, rank, world_size):

    ddp_setup(rank, world_size)  # NEW: 프로세스 그룹 초기화
    device = torch.device("cuda", rank)

    torch.manual_seed(123)

    # 새로운 기능: 1개의 GPU에서만 정보 인쇄
    if rank == 0:
        print(f"PyTorch version: {torch.__version__}")
        if torch.cuda.is_available():
            print(f"CUDA version: {torch.version.cuda}")

            capability = torch.cuda.get_device_capability()
            if capability[0] >= 7:  # 볼타(7.0+), 튜링(7.5+), 암페어(8.0+), 호퍼(9.0+)
                torch.set_float32_matmul_precision("high")
                print("Uses tensor cores")
            else:
                print("Tensor cores not supported on this GPU. Using default precision.")
        print()

    ##############################
    # 필요한 경우 데이터 다운로드
    ##############################

    file_path = "middlemarch.txt"
    url = "https://www.gutenberg.org/cache/epub/145/pg145.txt"

    # 신규: 한 번만 다운로드하세요.
    if rank == 0:
        if not os.path.exists(file_path):
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            text_data = response.text
            with open(file_path, "w", encoding="utf-8") as file:
                file.write(text_data)
    # NEW: 모든 프로세스는 GPU 인덱스를 사용하여 순위 0이 완료될 때까지 기다립니다.
    torch.distributed.barrier(device_ids=[device.index])

    with open(file_path, "r", encoding="utf-8") as file:
        text_data = file.read()

    ##############################
    # 모델 초기화
    ##############################

    model = GPTModel(gpt_config)
    model = torch.compile(model)
    model = model.to(device)
    model = model.to(torch.bfloat16)
    # NEW: DDP를 사용한 랩 모델
    model = DDP(model, device_ids=[rank])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"],
        fused=True
    )

    ##############################
    # 데이터로더 설정
    ##############################

    # 열차/검증 비율
    train_ratio = 0.90
    split_idx = int(train_ratio * len(text_data))

    train_loader = create_dataloader_v1(
        text_data[:split_idx],
        batch_size=settings["batch_size"],
        max_length=gpt_config["context_length"],
        stride=gpt_config["context_length"],
        drop_last=True,
        num_workers=4
    )

    val_loader = create_dataloader_v1(
        text_data[split_idx:],
        batch_size=settings["batch_size"],
        max_length=gpt_config["context_length"],
        stride=gpt_config["context_length"],
        drop_last=False,
        num_workers=4
    )

    ##############################
    # 기차 모델
    ##############################

    train_losses, val_losses, tokens_seen = train_model_simple_with_timing(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=settings["num_epochs"],
        eval_freq=5,
        eval_iter=1,
        start_context="Every effort moves you",
    )

    # 새로운 기능: 분산 프로세스 정리
    destroy_process_group()

    return train_losses, val_losses, tokens_seen, model


if __name__ == "__main__":

    # 새로운 기능: 환경 변수에서 순위 및 세계 크기 추출
    if "WORLD_SIZE" in os.environ:
        world_size = int(os.environ["WORLD_SIZE"])
    else:
        world_size = 1

    if "LOCAL_RANK" in os.environ:
        rank = int(os.environ["LOCAL_RANK"])
    elif "RANK" in os.environ:
        rank = int(os.environ["RANK"])
    else:
        rank = 0

    GPT_CONFIG_124M = {
        "vocab_size": 50304,     # 어휘 크기
        "context_length": 1024,  # 훈련 예시당 입력 토큰
        "emb_dim": 768,          # 임베딩 차원
        "n_heads": 12,           # 주의 헤드 수
        "n_layers": 12,          # 레이어 수
        "drop_rate": 0.1,        # 탈락률
        "qkv_bias": False        # 쿼리-키-값 편향
    }

    OTHER_SETTINGS = {
        "learning_rate": 5e-4,  # * world_size, # NEW: 여러 GPU를 고려하여 학습 속도를 높입니다.
        "num_epochs": 50,
        "batch_size": 32,
        "weight_decay": 0.1
    }

    ###########################
    # 훈련 시작
    ###########################

    train_losses, val_losses, tokens_seen, model = main(
        GPT_CONFIG_124M, OTHER_SETTINGS,
        rank, world_size  # 새로운
    )

    ###########################
    # 훈련 후
    ###########################

    # NEW: 플롯을 1개만 생성하세요.
    if rank == 0:
        # 플롯 결과
        epochs_tensor = torch.linspace(0, OTHER_SETTINGS["num_epochs"], len(train_losses))
        plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses)
        plt.savefig("loss.pdf")

    # 모델 저장 및 로드
    #
    # 컴파일 = hasattr(모델, "_orig_mod")
    # 컴파일된 경우:
    #     torch.save(model._orig_mod.state_dict(), "model.pth")
    # 또 다른:
    #     torch.save(model.state_dict(), "model.pth")
    #
    # 모델 = GPTModel(GPT_CONFIG_124M)
    # model.load_state_dict(torch.load("model.pth", Weights_only=True))
