import numpy as np
from numpy.typing import NDArray
from typing import Tuple


class Solution:
    def train(self, x: NDArray[np.float64], y: NDArray[np.float64], epochs: int, lr: float) -> Tuple[NDArray[np.float64], float]:

        w = np.zeros(len(x[0]))
        b = 0
        
        for _ in range(epochs):

            y_hat = np.dot(x,w) + b
            loss = np.mean(np.square(y_hat - y))

            dL_dw = (2/len(x))*np.dot(x.T,y_hat - y)
            dL_db = (2/len(x))*np.sum(y_hat - y)


            w = w -lr*dL_dw
            b = b -lr*dL_db

            y_hat = x*w + b

        return np.round(w,5), np.round(b,5)
        
