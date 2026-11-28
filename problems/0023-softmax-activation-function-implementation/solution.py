import math
import numpy as np 

def softmax(scores: list[float]) -> list[float]:
    # Your code here
    scores = np.array(scores)
    mx = np.max(scores)
    exp_scores = np.exp(scores-mx)
    exp_sum = np.sum(exp_scores)
    logits = exp_scores/exp_sum
    
    return logits

