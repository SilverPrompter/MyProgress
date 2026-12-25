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

    def __sub__(self, other):
        return self + other * Value(-1)

    def __pow__(self,n):
        out = Value(self.data ** n, (self,), '**')
        out.n = n
        return out

    def backwards_grad(self):
        if self.op =="+":
            for p in self.parents:
                p.grad += self.grad
        elif self.op =="*":
            self.parents[0].grad += self.parents[1].data * self.grad
            self.parents[1].grad += self.parents[0].data * self.grad
        elif self.op =="**":
            self.parents[0].grad += self.n * self.parents[0].data ** (self.n - 1) * self.grad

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
