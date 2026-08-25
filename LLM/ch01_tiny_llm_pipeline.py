"""LLM from scratch 1장 예제 파이프라인 (미니 텍스트 생성 모델).

목적:
- 문자열 토큰화 -> 미니배치 구성 -> 어텐션 모델 학습/추론의 전체 흐름을 직접 구현한다.
- [Batch, Seq_len, Dim] 형태의 텐서가 각 단계에서 어떻게 변하는지 추적한다.

비유:
- PLC에서 특정 시점의 센서 값 시퀀스로 다음 시점 값을 예측하듯,
  모델도 현재 토큰 열(seq_len)로 다음 토큰을 예측한다.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(7)


# 1) 원시 텍스트를 문자 토큰으로 바꿔 학습에 쓰기 좋은 정수 시퀀스로 구성
RAW_TEXT = """센서는 초 단위로 값을 기록한다.
값이 정상 범위를 벗어나면 경보를 울린다.
비정상 패턴이 반복될수록 다음 패턴을 예측하는 모델의 중요도가 커진다.
LLM도 이전 토큰으로 다음 토큰을 예측하는 방식으로 동작한다.
""".strip()

vocab = sorted(set(RAW_TEXT))
CHAR_TO_ID = {ch: i for i, ch in enumerate(vocab)}
ID_TO_CHAR = {i: ch for i, ch in enumerate(vocab)}
VOCAB_SIZE = len(vocab)


def encode(text: str) -> list[int]:
    """문자열을 토큰 ID 시퀀스로 변환한다."""
    return [CHAR_TO_ID[ch] for ch in text]


def decode(ids: list[int]) -> str:
    """토큰 ID 시퀀스를 문자열로 복원한다."""
    return "".join(ID_TO_CHAR[i] for i in ids)


tokens = torch.tensor(encode(RAW_TEXT), dtype=torch.long, device=DEVICE)  # [전체 토큰 수]
split = int(0.9 * len(tokens))
train_tokens = tokens[:split]
val_tokens = tokens[split:]

# 2) 데이터 파이프라인 설정
BATCH_SIZE = 16
CONTEXT_LENGTH = 32


def get_batch(split: str = "train") -> tuple[torch.Tensor, torch.Tensor]:
    """훈련/검증 미니배치 x, y를 반환한다."""
    source = train_tokens if split == "train" else val_tokens
    if len(source) <= CONTEXT_LENGTH:
        raise ValueError("데이터가 짧습니다. RAW_TEXT를 늘리세요.")

    max_start = len(source) - CONTEXT_LENGTH - 1
    starts = torch.randint(0, max_start, (BATCH_SIZE,), device=DEVICE)

    x = torch.stack([source[s : s + CONTEXT_LENGTH] for s in starts])  # [Batch, Seq_len]
    y = torch.stack([source[s + 1 : s + CONTEXT_LENGTH + 1] for s in starts])  # [Batch, Seq_len]
    return x, y


class CausalSelfAttention(nn.Module):
    """인과적 자기어텐션 블록."""

    def __init__(self, emb_dim: int, num_heads: int, context_length: int):
        super().__init__()
        assert emb_dim % num_heads == 0, "emb_dim은 num_heads의 배수여야 합니다."

        self.num_heads = num_heads
        self.head_dim = emb_dim // num_heads
        self.scale = self.head_dim ** -0.5

        # [Batch, Seq_len, Dim] -> [Batch, Seq_len, 3*Dim]
        self.qkv_proj = nn.Linear(emb_dim, emb_dim * 3, bias=False)
        self.out_proj = nn.Linear(emb_dim, emb_dim, bias=False)

        # 미래 토큰 참조를 막는 마스크
        self.register_buffer("causal_mask", torch.tril(torch.ones(context_length, context_length)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        B, T, D = x.shape
        qkv = self.qkv_proj(x)  # [B, T, 3D]
        q, k, v = qkv.split(D, dim=-1)  # 각 [B, T, D]

        # [B, H, T, Dh] 형태로 분할
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        att = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, T, T]
        att = att.masked_fill(self.causal_mask[:T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)

        y = torch.matmul(att, v)  # [B, H, T, Dh]
        y = y.transpose(1, 2).contiguous().view(B, T, D)  # [B, T, D]
        return self.out_proj(y)


class FeedForward(nn.Module):
    """간단한 FFN 블록."""

    def __init__(self, emb_dim: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(emb_dim, emb_dim * 4),
            nn.ReLU(),
            nn.Linear(emb_dim * 4, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class TransformerBlock(nn.Module):
    """LayerNorm -> self-attention -> FFN으로 구성된 트랜스포머 블록."""

    def __init__(self, emb_dim: int, num_heads: int, context_length: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(emb_dim)
        self.norm2 = nn.LayerNorm(emb_dim)
        self.attn = CausalSelfAttention(emb_dim, num_heads, context_length)
        self.ffn = FeedForward(emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.attn(self.norm1(x))
        x = x + h
        h = self.ffn(self.norm2(x))
        x = x + h
        return x


class TinyLLM(nn.Module):
    """초소형 언어 모델: 임베딩 + 블록 스택 + 선형 출력."""

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        emb_dim: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
    ):
        super().__init__()
        self.context_length = context_length

        self.token_embedding = nn.Embedding(vocab_size, emb_dim)  # [V, D]
        self.position_embedding = nn.Embedding(context_length, emb_dim)  # [context_length, D]
        self.blocks = nn.ModuleList(
            [TransformerBlock(emb_dim, num_heads, context_length) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(emb_dim)
        self.output_layer = nn.Linear(emb_dim, vocab_size)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        if T > self.context_length:
            raise ValueError(f"입력 길이 T={T}가 context_length={self.context_length}를 넘습니다.")

        pos = torch.arange(0, T, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(pos)[None, :, :]  # [B, T, D]

        for block in self.blocks:
            x = block(x)

        logits = self.output_layer(self.norm(x))  # [B, T, V]
        if targets is None:
            return logits, None

        # CE loss: [B*T, V] vs [B*T]
        loss = F.cross_entropy(logits.reshape(B * T, -1), targets.reshape(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_tokens: int = 80, temperature: float = 1.0) -> torch.Tensor:
        """현재 시퀀스에서 다음 토큰을 반복 샘플링해 생성한다."""
        for _ in range(max_tokens):
            idx_input = idx[:, -self.context_length :]
            logits, _ = self(idx_input)

            next_logits = logits[:, -1, :] / temperature
            probs = F.softmax(next_logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)

        return idx


def evaluate(model: TinyLLM, split: str = "val", steps: int = 20) -> float:
    """검증 데이터에서 평균 손실을 계산한다."""
    model.eval()
    total_loss = 0.0
    for _ in range(steps):
        x, y = get_batch(split)
        _, loss = model(x, y)
        total_loss += float(loss.item())
    model.train()
    return total_loss / steps


def train() -> None:
    """짧은 학습 루프 실행."""
    model = TinyLLM(
        vocab_size=VOCAB_SIZE,
        context_length=CONTEXT_LENGTH,
        emb_dim=64,
        num_layers=2,
        num_heads=4,
    ).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    total_steps = 120
    for step in range(1, total_steps + 1):
        x, y = get_batch("train")
        _, loss = model(x, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 20 == 0 or step == 1:
            val_loss = evaluate(model, "val", steps=10)
            print(f"step={step:03d}, train_loss={loss.item():.4f}, val_loss={val_loss:.4f}")

    prompt = "센서"
    prompt_ids = torch.tensor([encode(prompt)], dtype=torch.long, device=DEVICE)
    generated = model.generate(prompt_ids, max_tokens=80, temperature=0.9)[0].tolist()

    print("\n=== 생성 결과 ===")
    print(decode(generated))


if __name__ == "__main__":
    train()
