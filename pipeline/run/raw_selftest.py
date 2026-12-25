"""Data-free check of the camera clock match in raw.py: python -m pipeline.run.raw_selftest"""

from .raw import counter_lead


def frames(first, last, ahead=0):
    return [(n + ahead, (1.0 + n // 4, 5.0 + 0.1 * (n // 4))) for n in range(first, last)]


def main():
    front = frames(1000, 1720)
    for ahead in (297, 0, -40):
        assert counter_lead(front, frames(1002, 1722, ahead)) == ahead
    assert counter_lead(front, []) is None
    assert counter_lead(front, [(5, (0.0, 0.0))]) is None
    print("PASS")


if __name__ == "__main__":
    main()
