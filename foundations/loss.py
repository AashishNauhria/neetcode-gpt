import numpy as np
from numpy.typing import NDArray


class Solution:

    def binary_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:

        epsilon = 1e-7
        y_pred = np.clip(y_pred, epsilon, 1-epsilon)
        output = 0

        for i in range(len(y_pred)):
            output = output + y_true[i]*np.log(y_pred[i]) + (1-y_true[i])*np.log(1-y_pred[i])

        output = output*(-1/len(y_pred))

        return np.round(output,4)


        # y_true: true labels (0 or 1)
        # y_pred: predicted probabilities
        # Hint: clip y_pred to [1e-7, 1 - 1e-7] to avoid log(0)
        # return round(your_answer, 4)
        

    def categorical_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # y_true: one-hot encoded true labels (shape: n_samples x n_classes)
        # y_pred: predicted probabilities (shape: n_samples x n_classes)
        # Hint: clip y_pred to [1e-7, 1 - 1e-7] to avoid log(0)
        # return round(your_answer, 4)


        epsilon = 1e-7
        y_pred = np.clip(y_pred, epsilon, 1-epsilon)

        output = -np.mean(
            np.sum(y_true * np.log(y_pred), axis =1)


        )

        return round(output, 4)
        pass
