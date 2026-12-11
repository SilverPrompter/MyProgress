putin = 2
bias = 0
def neuron_loss(w):
    target = 1
    text = 1
    z =w * putin + bias
    a = max(0.0,z)
    loss = (a - target)**2
    return (loss)

print(neuron_loss(-1))

def slope(f, w):
    h = 0.0001
    return (f(w + h) - f(w - h)) / (2 * h)

print(slope(neuron_loss,-1))


def chain_slope(w):
    TARGET= 1
    z = (w * putin) + bias
    r = max(z,0.0)
    dz_dw = putin
    if z > 0:
        x = 1
    else:
        x = 0
    dl_da = 2*( r - TARGET)
    return dz_dw * dl_da * x


print(chain_slope(-1))
