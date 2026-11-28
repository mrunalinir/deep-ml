import numpy as np

def log_softmax(scores: np.ndarray) -> np.ndarray:
    # Your code here
    mx = np.max(scores)
    scores = scores - mx 
    exp_score = np.exp(scores)
    exp_sum = np.sum(exp_score)
    logits = exp_score/exp_sum
    log_logits = np.log(logits)

    return log_logits