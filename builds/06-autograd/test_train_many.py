import io, contextlib, pathlib, runpy
with contextlib.redirect_stdout(io.StringIO()):
    from autograd import Value

HERE = pathlib.Path(__file__).parent
DATA = [(1, 8), (2, 10), (3, 12)]

def total_loss(wv, bv, data, mean):
    w, b, total = Value(wv), Value(bv), Value(0)
    for x, target in data:
        total += (w * Value(x) + b - Value(target)) ** 2
    out = total * Value(1 / len(data)) if mean else total
    return w, b, out

def test_sum_matches_hand_calculation():
    w, b, total = total_loss(3, 1, DATA, mean=False)
    total.backwards()
    assert (total.data, w.grad, b.grad) == (29, -32, -18)

def test_mean_divides_loss_and_gradient_by_n():
    w, b, ave = total_loss(3, 1, DATA, mean=True)
    ave.backwards()
    assert abs(ave.data - 29 / 3) < 1e-9 and abs(w.grad + 32 / 3) < 1e-9

def test_gradient_check():
    h = 1e-6
    w, b, ave = total_loss(3.0, 1.0, DATA, mean=True)
    ave.backwards()
    num = (total_loss(3 + h, 1, DATA, True)[2].data - total_loss(3 - h, 1, DATA, True)[2].data) / (2 * h)
    assert abs(num - w.grad) < 1e-4

def test_edge_repeating_the_data_does_not_change_the_mean_gradient():
    grads = []
    for data in (DATA, DATA * 10):
        w, b, ave = total_loss(3, 1, data, mean=True)
        ave.backwards()
        grads.append(w.grad)
    assert abs(grads[0] - grads[1]) < 1e-9

def test_script_finds_the_pattern():
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        runpy.run_path(str(HERE / "train_many.py"))
    step, loss, w, b = out.getvalue().splitlines()[-1].split()
    assert abs(float(w) - 2) < .01 and abs(float(b) - 6) < .01
    assert abs(float(w) * 10 + float(b) - 26) < .05   # an input it never saw
