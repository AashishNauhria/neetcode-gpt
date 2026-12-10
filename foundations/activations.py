import numpy as np
from numpy.typing import NDArray


class Solution:
    
    def sigmoid(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        output = 1/(1+ np.exp(-z))
        return np.round(output,5)
        # z is a 1D NumPy array
        # Formula: 1 / (1 + e^(-z))
        # return np.round(your_answer, 5)
        pass

    def relu(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        output =[]

        for i in range(len(z)):
            if z[i] == 0 or z[i] <=0:
                output.append(0.0)
            else:
                output.append(z[i])

        return output

        # z is a 1D NumPy array
        # Formula: max(0, z) element-wise
        pass
