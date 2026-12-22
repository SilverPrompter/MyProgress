import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from autograd import Value, visit

def build(wv=3.0, xv=2.0, bv=1.0, cv=2.0):
    w, x, b, c = Value(wv), Value(xv), Value(bv), Value(cv)
    a = w * x
    s = a + b
    L = s * c
    return w, x, b, c, a, s, L

def test_order_parents_first():
    w, x, b, c, a, s, L = build()
    order = []
    visit(L, order)
    assert order == [w, x, a, b, s, c, L]

def test_backwards_matches_hand_rules():
    w, x, b, c, a, s, L = build()
    L.backwards()
    # L = (w*x + b) * c
    assert (s.grad, c.grad) == (2.0, 7.0)
    assert (a.grad, b.grad) == (2.0, 2.0)
    assert (w.grad, x.grad) == (4.0, 6.0)

def test_gradient_check_against_nudge():
    nudge = 1e-6
    names = ["w", "x", "b", "c"]
    base = dict(wv=3.0, xv=2.0, bv=1.0, cv=2.0)
    leaves = build(**base)
    leaves[-1].backwards()
    for i, name in enumerate(names):
        up = dict(base); up[name[0] + "v"] += nudge
        dn = dict(base); dn[name[0] + "v"] -= nudge
        slope = (build(**up)[-1].data - build(**dn)[-1].data) / (2 * nudge)
        assert abs(slope - leaves[i].grad) < 1e-4, (name, slope, leaves[i].grad)

def test_edge_lone_leaf():
    leaf = Value(5.0)
    leaf.backwards()
    assert leaf.grad == 1

def test_box_used_twice():
    # y = a + a with a = w * x: worked by hand with the nudge method (w 4, x 6)
    w, x = Value(3.0), Value(2.0)
    a = w * x
    y = a + a
    order = []
    visit(y, order)
    assert order == [w, x, a, y]
    y.backwards()
    assert (a.grad, w.grad, x.grad) == (2, 4.0, 6.0)

def test_box_times_itself():
    # y = a * a: slope is 2a
    a = Value(3.0)
    y = a * a
    y.backwards()
    assert a.grad == 6.0
