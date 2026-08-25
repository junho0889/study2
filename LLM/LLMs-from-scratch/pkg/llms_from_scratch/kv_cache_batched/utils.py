# Copyright (c) Apache License 2.0에 따른 Sebastian Raschka(LICENSE.txt 참조).
# "처음부터 대규모 언어 모델 구축" 소스
#   - https://www.manning.com/books/build-a-large-언어-model-from-scratch
# 코드: https://github.com/rasbt/LLMs-from-scratch

class KVCache:
    def __init__(self, n_layers, batch_size):
        self.cache = [
            [None for _ in range(batch_size)] for _ in range(n_layers)
        ]

    def get(self, layer_idx, batch_idx):
        return self.cache[layer_idx][batch_idx]

    def update(self, layer_idx, batch_idx, value):
        self.cache[layer_idx][batch_idx] = value

    def get_layer(self, layer_idx):
        return self.cache[layer_idx]

    def reset(self):
        for layer in self.cache:
            for i in range(len(layer)):
                layer[i] = None