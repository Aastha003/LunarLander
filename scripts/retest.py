"""Re-run the final 100-episode test for saved runs (used after fixing the success definition).

    python scripts/retest.py results/runs results/tuning
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from rl.common import evaluate  # noqa: E402
from robustness import load_policy  # noqa: E402
from train import TEST_SEED_BASE  # noqa: E402

torch.set_num_threads(1)
for root in sys.argv[1:]:
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        if not os.path.exists(os.path.join(d, "summary.json")):
            continue
        meta, pol = load_policy(d)
        test = pd.DataFrame(evaluate(pol, 100, TEST_SEED_BASE + 1000 * meta["seed"]))
        test.to_csv(os.path.join(d, "test.csv"), index=False)
        s = json.load(open(os.path.join(d, "summary.json")))
        s.update(test_mean=test.ret.mean(), test_success=test.success.mean(), test_main_fires=test.main_fires.mean(),
                 test_side_fires=test.side_fires.mean(), test_len=test.len.mean())
        json.dump(s, open(os.path.join(d, "summary.json"), "w"), indent=2, default=float)
        print(os.path.basename(d), round(s["test_mean"], 1), s["test_success"])
