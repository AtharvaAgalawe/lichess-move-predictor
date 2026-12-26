import numpy as np

from move_predictor.models import ConditionalLogit


def test_conditional_logit_probs_sum_to_one_and_keep_input_order() -> None:
    rng = np.random.default_rng(0)
    groups = np.array(["b", "a", "b", "a", "b"], dtype=object)
    x = rng.normal(size=(5, 3))
    model = ConditionalLogit(l2=0.01, max_iter=100)
    y = np.array([1, 0, 0, 1, 0])
    model.fit(x, y, groups)
    probs = model.predict_proba(x, groups)
    assert probs.shape == (5,)
    assert np.isclose(probs[[0, 2, 4]].sum(), 1.0)
    assert np.isclose(probs[[1, 3]].sum(), 1.0)


def test_conditional_logit_learns_a_simple_preference() -> None:
    keys = np.array(["g1", "g1", "g2", "g2"])
    x = np.array([[1.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
    y = np.array([1, 0, 1, 0])
    model = ConditionalLogit(l2=0.0, max_iter=200)
    model.fit(x, y, keys)
    probs = model.predict_proba(x, keys)
    assert probs[0] > 0.5 and probs[2] > 0.5
    assert probs[1] < 0.5 and probs[3] < 0.5
