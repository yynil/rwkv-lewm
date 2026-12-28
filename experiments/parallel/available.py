"""Cheap preflight from the original remote scheduler before selecting the execution mode."""

from device import query
from paired_train import LENGTH, OK, read, source


def available():
    if not OK.is_file():
        return False
    proof = read(OK)
    if (
        proof["source"] != source()
        or proof["replay"] != read(LENGTH / "results/cuda-16.json")["replay"]
    ):
        return False
    for i in range(3):
        name, free, load = query(i, "gpu", "name,memory.free,utilization.gpu").split(",")
        if (
            "4090" not in name
            or int(free) < 21000
            or int(load) > 10
            or query(i, "compute-apps", "pid")
        ):
            return False
    return True


if __name__ == "__main__":
    raise SystemExit(0 if __debug__ and available() else 1)
