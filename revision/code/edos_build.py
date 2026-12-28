"""EDOS (Kirk et al., SemEval-2023 Task 10; CC0) test partition mapped to the REACH labels, for transfer only.
  not sexist -> none; 1. threats, plans to harm and incitement -> threatening; 2. derogation -> derogation;
  3. animosity -> animosity; 4. prejudiced discussions -> excluded (no REACH equivalent).
Usage: python edos_build.py <edos_labelled_aggregated.csv> <out_dir>
"""

import os
import sys

import pandas as pd

MAP = {"none": "none", "1. threats, plans to harm and incitement": "threatening", "2. derogation": "derogation",
       "3. animosity": "animosity"}


def main():
    d = pd.read_csv(sys.argv[1])
    d = d[d.split == "test"]
    d["type"] = d.label_category.map(MAP)
    print(d.label_category.value_counts().to_dict())
    d = d[d.type.notna()].rename(columns={"rewire_id": "id"})[["id", "text", "type"]].reset_index(drop=True)
    os.makedirs(sys.argv[2], exist_ok=True)
    d.to_csv(os.path.join(sys.argv[2], "edos_test.csv"), index=False)
    print("test", len(d), d.type.value_counts().to_dict())


if __name__ == "__main__":
    main()
