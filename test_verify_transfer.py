"""Small brute-force checks for the exact transfer replay."""
from fractions import Fraction
import numpy as np
from verify_transfer import counts, choices, check_grid


def brute(matrix, y):
    m = len(y)//10
    result = []
    for col in matrix.T:
        z = sorted(col, reverse=True)[m-1]
        share = Fraction(m-int(sum(col > z)), int(sum(col == z)))
        result.append([sum(share if x == z else int(x > z) for x in col[y == t])
                       for t in range(10)])
    return result


def test_replay():
    rng = np.random.default_rng(9987)
    for m in (1, 3, 5, 10):
        for width in (2, 5, 15, 16):
            y = rng.permutation(np.repeat(np.arange(10), m))
            ids = np.tile(np.arange(width), (len(y), 1))
            exact, replay = [], []
            for side in range(2):
                matrix = rng.integers(0, 4, size=ids.shape)
                matrix[rng.random(size=ids.shape) < .85] = 0
                matrix[:, 0] = 0
                matrix[:, -1] = int(side == 0)
                exact.append(brute(matrix, y))
                num, den = counts(ids, matrix, y, width)
                for j, t in np.ndindex(num.shape):
                    assert exact[-1][j][t] == Fraction(int(num[j,t]), int(den[j,0]))
                replay.append((num, den))
            a, b = exact
            for t in range(10):
                for i, decision in enumerate(choices(*replay)):
                    def rank(j):
                        u, v = a[j][t], b[j][t]
                        return (u, v, (u+v)/2, min(u,v))[i]
                    assert max(range(width), key=rank) == decision[t]


def test_detection():
    records = dict(A=(0, (1,0,0,0,0)), B=(1, (0,1,0,0,0)),
                   mean=(2, (.8,.4,0,0,0)), min=(3, (.55,.55,0,0,0)))
    check_grid(records)
    for rule in records:
        try:
            check_grid(dict(records, **{rule: (4, (0,0,0,0,0))}))
        except ValueError:
            continue
        raise AssertionError(f"Failed to flag a dominated choice for {rule}")


if __name__ == "__main__":
    test_replay()
    test_detection()
    print("Transfer replay matches the dense rational oracle and flags dominated winners.")
