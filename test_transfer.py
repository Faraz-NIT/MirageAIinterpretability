"""Small deterministic tests without model or dataset dependencies."""
import numpy as np
from run_transfer import fixed, rank, select, make_rows


def test_select():
    # Four distinct optima, then an exact tie and an all-zero column.
    a = np.array([[10, 0, 0], [0, 3, 0], [9, 3, 0], [6, 0, 0]], float)
    b = np.array([[0, 0, 0], [10, 3, 0], [4, 3, 0], [6, 0, 0]], float)
    got = select(a, b)
    assert set(got) == {'A', 'B', 'mean', 'min'}
    for rule, f in zip(('A', 'B', 'mean', 'min'), range(4)):
        np.testing.assert_array_equal(got[rule], [f, 1, 0])

    # Mathematically equal means differ by one float64 rounding step.
    a = np.array([[0.15], [0.1]])
    b = np.array([[0.15], [0.2]])
    assert select(a, b)['mean'][0] == 1


def test_rank():
    # At coverage two, unit 0 takes one of three tied slots after its top hit.
    # Unit 1 fills a spare slot from zeros. Unit 2 has two exact positives.
    ids = np.tile(np.arange(4), (4, 1))
    vals = np.array([[3, 1, 0, 0], [2, 0, 0, 0],
                     [2, 0, 1, 0], [2, 0, 1, 0]], dtype=np.float32)
    y = np.array([0, 0, 1, 1])
    a = fixed(ids, vals, y, 4, 2, 2)
    b = fixed(ids, vals, 1-y, 4, 2, 2)
    np.testing.assert_array_equal(a[0], [[4, 2], [4, 2], [0, 4], [4, 4]])
    np.testing.assert_array_equal(a[1], [3, 3, 2, 4])
    got = rank(a, b)
    for rule, expected in dict(A=[0, 2], B=[2, 0], mean=[0, 0], min=[3, 3]).items():
        np.testing.assert_array_equal(got[rule], expected)


def test_rows():
    targets = np.arange(10) + 10
    labels = np.arange(10)
    ids = labels[:, None]
    vals = np.ones_like(ids, dtype=np.float32)
    a = fixed(ids, vals, labels, 10, 10, 1)
    b = fixed(ids[::-1], vals, labels, 10, 10, 1)
    zero = fixed(ids, vals * 0, labels, 10, 10, 1)
    key = dict(token='cls', layer=2, panel='synthetic', draw=-1, seed=-1)
    rows = make_rows(key, targets, rank(a, b), [a, b, b, a, zero], 10, 1)
    assert len(rows) == 40
    assert list(rows[0]) == list(key) + [
        'target', 'rule', 'feature', 'discovery_a', 'discovery_b', 'test_a', 'test_b', 'test_c']
    for row in rows:
        t = row['target'] - 10
        f = row['feature']
        assert row['discovery_a'] == row['test_b'] == (1 if f == t else -1/9)
        assert row['discovery_b'] == row['test_a'] == (1 if f == 9-t else -1/9)
        assert row['test_c'] == 0


if __name__ == '__main__':
    test_select()
    test_rank()
    test_rows()
