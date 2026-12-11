import numpy as np
from numpy.typing import NDArray
from typing import List


class Solution:
    def forward(self, x: NDArray[np.float64], w: List[NDArray[np.float64]], b: List[NDArray[np.float64]]) -> NDArray[np.float64]:
        # x: 1D input array
        # weights: list of 2D weight matrices
        # biases: list of 1D bias vectors
        # Apply ReLU after each hidden layer, no activation on output layer
        # return np.round(your_answer, 5)

        for i in range(len(w)-1):
            z = np.dot(x, w[i]) + b[i]
            x = np.maximum(0, z)

        y_pred = np.dot(x, w[-1]) + b[-1]

        return np.round(y_pred,5)



        pass
