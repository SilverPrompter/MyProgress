import io, contextlib, pathlib, runpy
with contextlib.redirect_stdout(io.StringIO()):
    from autograd import Value

HERE = pathlib.Path(__file__).parent

def squared_error(wv, bv, xv=2.0, target=10.0):
    w, x, b = Value(wv), Value(xv), Value(bv)
    err = w * x + b + Value(-target)
    return w, b, err * err

def test_gradients_match_hand_calculation():
    w, b, loss = squared_error(3.0, 1.0)
    loss.backwards()
    assert (loss.data, w.grad, b.grad) == (9.0, -12.0, -6.0)

def test_gradient_check():
    h = 1e-6
    w, b, loss = squared_error(3.0, 1.0)
    loss.backwards()
    num_w = (squared_error(3.0 + h, 1.0)[2].data - squared_error(3.0 - h, 1.0)[2].data) / (2 * h)
    num_b = (squared_error(3.0, 1.0 + h)[2].data - squared_error(3.0, 1.0 - h)[2].data) / (2 * h)
    assert abs(num_w - w.grad) < 1e-4 and abs(num_b - b.grad) < 1e-4

def test_edge_zero_error_gives_zero_gradient():
    w, b, loss = squared_error(4.2, 1.6)   # predicts 10, the target
    loss.backwards()
    assert abs(loss.data) < 1e-20 and abs(w.grad) < 1e-9 and abs(b.grad) < 1e-9

def test_train_script_loss_falls_every_step():
    # catches missing zeroing: without it the loss swings instead of settling
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        runpy.run_path(str(HERE / "train.py"))
    losses = [float(l.split()[1]) for l in out.getvalue().splitlines() if len(l.split()) == 2]
    assert len(losses) == 20
    assert abs(losses[1] - 7.29) < 1e-9
    assert all(b < a for a, b in zip(losses, losses[1:]))
