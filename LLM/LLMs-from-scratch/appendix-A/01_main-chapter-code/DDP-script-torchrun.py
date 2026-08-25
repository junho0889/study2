# Copyright (c) Apache License 2.0에 따른 Sebastian Raschka(LICENSE.txt 참조).
# "처음부터 대규모 언어 모델 구축" 소스
#   - https://www.manning.com/books/build-a-large-언어-model-from-scratch
# 코드: https://github.com/rasbt/LLMs-from-scratch

# 부록 A: PyTorch 소개(3부)

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# 새로운 수입품:
import os
import platform
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group


# NEW: 분산 프로세스 그룹을 초기화하는 기능(프로세스 1개/GPU)
# 이를 통해 프로세스 간의 통신이 가능해집니다.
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


class ToyDataset(Dataset):
    def __init__(self, X, y):
        self.features = X
        self.labels = y

    def __getitem__(self, index):
        one_x = self.features[index]
        one_y = self.labels[index]
        return one_x, one_y

    def __len__(self):
        return self.labels.shape[0]


class NeuralNetwork(torch.nn.Module):
    def __init__(self, num_inputs, num_outputs):
        super().__init__()

        self.layers = torch.nn.Sequential(
            # 첫 번째 은닉층
            torch.nn.Linear(num_inputs, 30),
            torch.nn.ReLU(),

            # 두 번째 은닉층
            torch.nn.Linear(30, 20),
            torch.nn.ReLU(),

            # 출력 레이어
            torch.nn.Linear(20, num_outputs),
        )

    def forward(self, x):
        logits = self.layers(x)
        return logits


def prepare_dataset():
    X_train = torch.tensor([
        [-1.2, 3.1],
        [-0.9, 2.9],
        [-0.5, 2.6],
        [2.3, -1.1],
        [2.7, -1.5]
    ])
    y_train = torch.tensor([0, 0, 0, 1, 1])

    X_test = torch.tensor([
        [-0.8, 2.8],
        [2.6, -1.6],
    ])
    y_test = torch.tensor([0, 1])

    # 최대 8개의 GPU에서 이 스크립트를 실행하려면 데이터세트 크기를 늘리려면 다음 줄의 주석 처리를 제거하세요.
    # 요인 = 4
    # X_train = torch.cat([X_train + torch.randn_like(X_train) * 0.1 for _ in range(factor)])
    # y_train = y_train.repeat(인수)
    # X_test = torch.cat([X_test + torch.randn_like(X_test) * 0.1 for _ in range(factor)])
    # y_test = y_test.repeat(계수)

    train_ds = ToyDataset(X_train, y_train)
    test_ds = ToyDataset(X_test, y_test)

    train_loader = DataLoader(
        dataset=train_ds,
        batch_size=2,
        shuffle=False,  # 신규: 아래의 DistributedSampler로 인해 거짓입니다.
        pin_memory=True,
        drop_last=True,
        # 새로운 기능: 샘플을 겹치지 않고 GPU 전체에서 청크 배치:
        sampler=DistributedSampler(train_ds)  # 새로운
    )
    test_loader = DataLoader(
        dataset=test_ds,
        batch_size=2,
        shuffle=False,
    )
    return train_loader, test_loader


# 신규: 래퍼
def main(rank, world_size, num_epochs):

    ddp_setup(rank, world_size)  # NEW: 프로세스 그룹 초기화

    train_loader, test_loader = prepare_dataset()
    model = NeuralNetwork(num_inputs=2, num_outputs=2)
    model.to(rank)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)

    model = DDP(model, device_ids=[rank])  # NEW: DDP로 모델을 감싸다
    # 이제 핵심 모델을 model.module로 액세스할 수 있습니다.

    for epoch in range(num_epochs):
        # 새로운 기능: 각 시대마다 다른 순서 섞기 순서를 갖도록 샘플러를 설정하세요.
        train_loader.sampler.set_epoch(epoch)

        model.train()
        for features, labels in train_loader:

            features, labels = features.to(rank), labels.to(rank)  # 신규: 순위 사용
            logits = model(features)
            loss = F.cross_entropy(logits, labels)  # 손실 함수

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 벌채 반출
            print(f"[GPU{rank}] Epoch: {epoch+1:03d}/{num_epochs:03d}"
                  f" | Batchsize {labels.shape[0]:03d}"
                  f" | Train/Val Loss: {loss:.2f}")

    model.eval()

    try:
        train_acc = compute_accuracy(model, train_loader, device=rank)
        print(f"[GPU{rank}] Training accuracy", train_acc)
        test_acc = compute_accuracy(model, test_loader, device=rank)
        print(f"[GPU{rank}] Test accuracy", test_acc)

    ####################################################
    # 새로운 내용(책에는 없음):
    except ZeroDivisionError as e:
        raise ZeroDivisionError(
            f"{e}\n\nThis script is designed for 2 GPUs. You can run it as:\n"
            "torchrun --nproc_per_node=2 DDP-script-torchrun.py\n"
            f"Or, to run it on {torch.cuda.device_count()} GPUs, uncomment the code on lines 103 to 107."
        )
    ####################################################

    destroy_process_group()  # 새로운 기능: 분산 모드를 완전히 종료합니다.


def compute_accuracy(model, dataloader, device):
    model = model.eval()
    correct = 0.0
    total_examples = 0

    for idx, (features, labels) in enumerate(dataloader):
        features, labels = features.to(device), labels.to(device)

        with torch.no_grad():
            logits = model(features)
        predictions = torch.argmax(logits, dim=1)
        compare = labels == predictions
        correct += torch.sum(compare)
        total_examples += len(compare)
    return (correct / total_examples).item()


if __name__ == "__main__":
    # 새로운 기능: 가능한 경우 torchrun에서 설정한 환경 변수를 사용하고, 그렇지 않은 경우 기본값은 단일 프로세스입니다.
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

    # 각 GPU 프로세스에서 중복 인쇄를 방지하려면 순위 0에만 인쇄하세요.
    if rank == 0:
        print("PyTorch version:", torch.__version__)
        print("CUDA available:", torch.cuda.is_available())
        print("Number of GPUs available:", torch.cuda.device_count())

    torch.manual_seed(123)
    num_epochs = 3
    main(rank, world_size, num_epochs)
