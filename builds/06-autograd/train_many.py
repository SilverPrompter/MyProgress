from autograd import Value

data = [(1, 8), (2, 10), (3, 12)]
w = Value(3)
b = Value(1)
lr = .1

for step in range(300):
    w.grad = 0
    b.grad = 0
    total = Value(0)
    for x, target in data:
        pred = w * Value(x) + b
        err = pred - Value(target)
        loss = err ** 2
        total += loss
    ave = total * Value(1 / len(data))
    ave.backwards()
    w.data = w.data - lr * w.grad
    b.data = b.data - lr * b.grad
    print(step, ave.data, w.data, b.data)
