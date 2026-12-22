class Value:
    def __init__(self, data, parents=(), op=''):
        self.data = data
        self.parents = parents
        self.op = op
        self.grad = 0

    def __mul__(self, other):
        return Value(self.data * other.data,(self,other),'*')

    def __add__(self, other):
        return Value(self.data + other.data,(self,other),'+')

    def backwards_grad(self):
        if self.op =="+":
            for p in self.parents:
                p.grad += self.grad
        elif self.op =="*":
            self.parents[0].grad += self.parents[1].data * self.grad
            self.parents[1].grad += self.parents[0].data * self.grad

    def backwards(self):
        order = []
        visit(self,order)
        self.grad = 1
        for p in reversed(order):
            p.backwards_grad()


def visit(box,order):
    if box not in order:
        for p in box.parents:
            visit(p,order)
        order.append(box)

w = Value(3.0)
x = Value(2.0)
b = Value(1.0)
z = w * x + b
print(z.data)
print(z.op)
z.backwards()
print(w.grad)
print(x.grad)
print(b.grad)
print(z.parents[0].grad)
