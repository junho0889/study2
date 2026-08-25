# 출처: https://github.com/openai/gpt-2/blob/master/src/encoder.py
# 특허:
# 수정된 MIT 라이센스

# 소프트웨어 저작권 (c) 2019 OpenAI

# 우리는 귀하가 GPT-2로 생성한 콘텐츠의 소유권을 주장하지 않으므로 귀하가 원하는 대로 처리할 수 있습니다.
# 책임감 있게 GPT-2를 사용하고 콘텐츠가 GPT-2를 사용하여 제작되었음을 명확하게 표시하시기 바랍니다.

# 이로써 이 소프트웨어의 사본을 취득한 모든 사람에게 무료로 허가가 부여됩니다.
# 제한 없이 소프트웨어를 다루기 위한 관련 문서 파일("소프트웨어"),
# 사용, 복사, 수정, 병합, 게시, 배포, 재라이센스 부여에 대한 권리를 포함하되 이에 국한되지 않습니다.
# 및/또는 소프트웨어 사본을 판매하고, 소프트웨어를 제공받은 사람에게 그렇게 하도록 허용합니다.
# 다음 조건이 적용됩니다:

# 위의 저작권 고지와 본 허가 고지가 포함되어야 합니다.
# 소프트웨어의 모든 사본 또는 상당 부분.
# 위의 저작권 표시와 본 허가 표시는 포함될 필요가 없습니다.
# 소프트웨어로 생성된 콘텐츠로.

# 소프트웨어는 명시적이든 묵시적이든 어떠한 종류의 보증도 없이 "있는 그대로" 제공됩니다.
# 상품성 보증을 포함하되 이에 국한되지 않고,
# 특정 목적에의 적합성 및 비침해. 어떠한 경우에도 저자나 저작권 보유자는
# 계약 행위에 관계없이 모든 청구, 손해 또는 기타 책임에 대해 책임을 집니다.
# 소프트웨어 또는 사용으로 인해 발생하거나 이와 관련하여 발생하는 불법 행위 또는 기타 행위
# 또는 소프트웨어의 기타 거래.

import os
import json
import regex as re
import requests
from tqdm import tqdm
from functools import lru_cache


@lru_cache()
def bytes_to_unicode():
    """
    Returns list of utf-8 byte and a corresponding list of unicode strings.
    The reversible bpe codes work on unicode strings.
    This means you need a large # of unicode characters in your vocab if you want to avoid UNKs.
    When you're at something like a 10B token dataset you end up needing around 5K for decent coverage.
    This is a significant percentage of your normal, say, 32K bpe vocab.
    To avoid that, we want lookup tables between utf-8 bytes and unicode strings.
    And avoids mapping to whitespace/control characters the bpe code barfs on.
    """
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    cs = [chr(n) for n in cs]
    return dict(zip(bs, cs))


def get_pairs(word):
    """
    Return set of symbol pairs in a word.
    Word is represented as tuple of symbols (symbols being variable-length strings).
    """
    pairs = set()
    prev_char = word[0]
    for char in word[1:]:
        pairs.add((prev_char, char))
        prev_char = char
    return pairs


class Encoder:
    def __init__(self, encoder, bpe_merges, errors="replace"):
        self.encoder = encoder
        self.decoder = {v: k for k, v in self.encoder.items()}
        self.errors = errors  # 디코딩 오류를 처리하는 방법
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self.bpe_ranks = dict(zip(bpe_merges, range(len(bpe_merges))))
        self.cache = {}

        # 대문자로 표시된 축약 버전에 대해 BPE 병합이 발생할 수 있도록 re.IGNORECASE를 추가해야 합니다.
        self.pat = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

    def bpe(self, token):
        if token in self.cache:
            return self.cache[token]
        word = tuple(token)
        pairs = get_pairs(word)

        if not pairs:
            return token

        while True:
            bigram = min(pairs, key=lambda pair: self.bpe_ranks.get(pair, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                    new_word.extend(word[i:j])
                    i = j
                except ValueError:
                    new_word.extend(word[i:])
                    break

                if word[i] == first and i < len(word) - 1 and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            new_word = tuple(new_word)
            word = new_word
            if len(word) == 1:
                break
            else:
                pairs = get_pairs(word)
        word = " ".join(word)
        self.cache[token] = word
        return word

    def encode(self, text):
        bpe_tokens = []
        for token in re.findall(self.pat, text):
            token = "".join(self.byte_encoder[b] for b in token.encode("utf-8"))
            bpe_tokens.extend(self.encoder[bpe_token] for bpe_token in self.bpe(token).split(" "))
        return bpe_tokens

    def decode(self, tokens):
        text = "".join([self.decoder[token] for token in tokens])
        text = bytearray([self.byte_decoder[c] for c in text]).decode("utf-8", errors=self.errors)
        return text


def get_encoder(model_name, models_dir):
    with open(os.path.join(models_dir, model_name, "encoder.json"), "r") as f:
        encoder = json.load(f)
    with open(os.path.join(models_dir, model_name, "vocab.bpe"), "r", encoding="utf-8") as f:
        bpe_data = f.read()
    bpe_merges = [tuple(merge_str.split()) for merge_str in bpe_data.split("\n")[1:-1]]
    return Encoder(encoder=encoder, bpe_merges=bpe_merges)


def download_vocab():
    # 수정된 코드
    subdir = "gpt2_model"
    if not os.path.exists(subdir):
        os.makedirs(subdir)
    subdir = subdir.replace("\\", "/")  # Windows에 필요한

    for filename in ["encoder.json", "vocab.bpe"]:
        r = requests.get("https://openaipublic.blob.core.windows.net/gpt-2/models/117M/" + filename, stream=True)

        with open(os.path.join(subdir, filename), "wb") as f:
            file_size = int(r.headers["content-length"])
            chunk_size = 1000
            with tqdm(ncols=100, desc="Fetching " + filename, total=file_size, unit_scale=True) as pbar:
                # 이더넷 패킷 크기가 약 1500바이트이므로 Chunk_size는 1k입니다.
                for chunk in r.iter_content(chunk_size=chunk_size):
                    f.write(chunk)
                    pbar.update(chunk_size)
