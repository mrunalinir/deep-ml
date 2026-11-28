import math

def softmax(scores: list[float]) -> list[float]:
    # Your code here
    mx = 0.0 
    for s in scores:
        mx = max(s, mx)
    exp_scores = [] 
    exp_sum = 0.0
    for s in scores:
        exp_s = math.exp(s-mx)
        exp_scores.append(exp_s)
        exp_sum += exp_s 
    
    for i in range(len(exp_scores)):
        exp_scores[i] = exp_scores[i]/exp_sum
    
    return exp_scores

