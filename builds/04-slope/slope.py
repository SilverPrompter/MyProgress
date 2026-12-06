def loss(w):
    return (w - 3) ** 2

def slope(f, w):
    h = 0.0001
    return (f(w + h) - f(w - h)) / (2 * h)

print(slope(loss, 0))


def descend(f, w, lr, steps):
    steps = steps
    while steps > 0:# repeat `steps` times:
        sl = slope(f,w)#     1. measure the slope at w      → you have slope(f, w)
        w = w - lr * sl #     2. move w downhill             → new_w = w − lr × slope
        print(w)# print w each time so you can watch it
        steps -= 1
    return w # return w at the end

descend(loss, 0, 1.05, 10)
