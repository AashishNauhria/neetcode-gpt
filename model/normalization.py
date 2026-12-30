import numpy as np
from numpy.typing import NDArray


class Solution:
    def forward(self, x: NDArray[np.float64], gamma: NDArray[np.float64], beta: NDArray[np.float64]) -> NDArray[np.float64]:
        # x: 1D feature vector
        mean = np.mean(x)
        variance = np.mean((x-mean)**2)
        eps = 1e-5
        x_hat = (x - mean) / (variance + eps)**(1/2)
        out = gamma * x_hat + beta
        return np.round(out, 5)
        
