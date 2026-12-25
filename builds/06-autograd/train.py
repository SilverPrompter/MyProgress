from autograd import Value

w = Value(3)
x = Value(2)
b = Value(1)
lr = .01

for step in range(20):
    w.grad = 0
    b.grad = 0
    pred = w * x + b
    err = pred + Value(-10)
    loss = err * err
    loss.backwards()
    w.data = w.data - lr * w.grad
    b.data = b.data - lr * b.grad
    print(step, loss.data)
