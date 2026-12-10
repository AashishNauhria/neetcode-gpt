import numpy as np
from numpy.typing import NDArray


class Solution:

    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:

        output =[]
        denominator = 0
        max_z = np.max(z)

        for i in range(len(z)):
            denominator = denominator + np.exp(z[i]-max_z)

        for i in range(len(z)):
            output.append(np.exp(z[i]-max_z)/denominator)


        return np.round(output,4)



        # z is a 1D NumPy array of logits
        # Hint: subtract max(z) for numerical stability before computing exp
        # return np.round(your_answer, 4)
        pass
