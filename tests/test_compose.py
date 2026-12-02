"""compose(stack controller + sparse) == the parts applied together; detach restores stock.  python tests/test_compose.py anyflow"""
import sys

import numpy as np

from gmsa.methods import build
from gmsa.models.pipes import PipeRunner


def main(key):
    R = PipeRunner(key)
    p = "A red fox walking through fresh snow, close-up, natural light."
    a0, _ = R.generate(p, 0)
    R.attach(build("sparse", density=0.2, dense_steps=1))
    a1, s1 = R.generate(p, 0)
    R.attach(build("compose", parts=[{"name": "schedule", "compute_steps": [0, 1, 2, 3]},
                                     {"name": "sparse", "density": 0.2, "dense_steps": 1}]))
    a2, s2 = R.generate(p, 0)
    print("sparse alone vs compose(schedule-all, sparse): max|diff|", np.abs(a1.astype(int) - a2.astype(int)).max(), s2["method"])
    assert np.array_equal(a1, a2)
    R.attach(build("compose", parts=[{"name": "schedule", "compute_steps": [0, 1, 3]},
                                     {"name": "sparse", "density": 0.2, "dense_steps": 1}]))
    a3, s3 = R.generate(p, 0)
    print("compose(skip step 2, sparse):", s3["method"]["pattern"], s3["method"]["nfe_equiv"], f"dit {s3['time']['dit']:.1f}s")
    R.detach()
    a4, _ = R.generate(p, 0)
    assert np.array_equal(a0, a4), "detach did not restore stock"
    print("OK")


if __name__ == "__main__":
    main(sys.argv[1])
