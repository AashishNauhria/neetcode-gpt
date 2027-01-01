import torch
import torch.nn as nn
from torchtyping import TensorType
from typing import List

class Solution:
    def get_dataset(self, positive: List[str], negative: List[str]) -> TensorType[float]:
        # 1. Build vocabulary: collect all unique words, sort them, assign integer IDs starting at 1
        total = positive + negative
        test = set()

        for sentence in total:
            for word in sentence.split():
                test.add(word)
        
        vocab ={}
        for i, word in enumerate(sorted(test), start =1):
            vocab[word] = i

        # 2. Encode each sentence by replacing words with their IDs
        encoded_sentences =[]
        for sentence in total:
            encoded_sentence =[]
            for word in sentence.split():
                encoded_sentence.append(vocab[word])

            encoded_sentences.append(encoded_sentence)

        # 3. Combine positive + negative into one list of tensors
        tensors = [torch.tensor(item, dtype=torch.long) for item in encoded_sentences]

        # 4. Pad shorter sequences with 0s using nn.utils.rnn.pad_sequence(tensors, batch_first=True)
        return nn.utils.rnn.pad_sequence(
            tensors,
            batch_first=True,
            padding_value=0
            )
