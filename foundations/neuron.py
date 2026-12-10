import numpy as np
from numpy.typing import NDArray


class Solution:
    def forward(self, x: NDArray[np.float64], w: NDArray[np.float64], b: float, activation: str) -> float:
        # x: 1D input array
        # w: 1D weight array (same length as x)
        # b: scalar bias
        # activation: "sigmoid" or "relu"
        #
        # Pre-activation: z = dot(x, w) + b
        # Sigmoid: σ(z) = 1 / (1 + exp(-z))
        # ReLU: max(0, z)
        # return round(your_answer, 5)

        y_pred = x @ w + b
        epsilon = 1e-7
        

        if activation == 'sigmoid':
            # y_pred = np.clip(y_pred, epsilon, 1-epsilon)
            output = 1 / (1 + np.exp(-y_pred))
            return np.round(output, 5)

        else:
            return np.round(np.maximum(0,y_pred),5)

