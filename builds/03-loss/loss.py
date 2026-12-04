import math



def softmax(a):
    exps = []
    probs = []
    total = 0
    for x in a:
        exps.append(math.exp(x))
        total += math.exp(x)
    for e in exps:
        probs.append(e/total)
    return probs


p = softmax([2,1,0])
print(p)
print(sum(p))

def cross_entropy(probs,correct):
    cross = -math.log(probs[correct])
    return cross

print(cross_entropy(p,0))
print(cross_entropy(p,2))
