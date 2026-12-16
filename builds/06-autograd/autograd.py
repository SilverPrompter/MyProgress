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

w = Value(3.0)
x = Value(2.0)
b = Value(1.0)
z = w * x + b
print(z.data)
print(z.op)
