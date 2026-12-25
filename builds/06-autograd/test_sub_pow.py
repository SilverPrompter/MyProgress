from autograd import Value

def numeric(f, v, h=1e-6):
    return (f(Value(v + h)).data - f(Value(v - h)).data) / (2 * h)

def test_sub_value_and_gradients():
    a, b = Value(7.0), Value(3.0)
    y = a - b
    y.backwards()
    assert (y.data, a.grad, b.grad) == (4.0, 1, -1)

def test_edge_node_minus_itself():
    a = Value(5.0)
    y = a - a
    y.backwards()
    assert (y.data, a.grad) == (0.0, 0)

def test_pow_matches_hand_calculation():
    a = Value(2)
    y = a ** 3
    y.backwards()
    assert (y.data, a.grad) == (8, 12)

def test_pow_gradient_check_inside_a_chain():
    # the power node is not the output, so its incoming gradient matters
    f = lambda a: (a * Value(3.0) - Value(1.0)) ** 3 * Value(2.0)
    a = Value(1.5)
    f(a).backwards()
    assert abs(numeric(f, 1.5) - a.grad) < 1e-3

def test_pow_two_agrees_with_multiplying():
    a, b = Value(-3.0), Value(-3.0)
    y, z = a ** 2, b * b
    y.backwards(); z.backwards()
    assert (y.data, a.grad) == (z.data, b.grad) == (9.0, -6.0)
