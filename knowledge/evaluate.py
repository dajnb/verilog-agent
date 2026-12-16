"""Development-set topic coverage only. No RTL generation or model calls."""

import csv
from pathlib import Path

from verilog_agent.rtl_rag import search


def main():
    with Path(__file__).with_name("topic_map.csv").open() as stream:
        cases = list(csv.DictReader(stream))
    top1 = top3 = empty = 0
    for case in cases:
        results = search(case["task_id"])
        topics = [r["id"].split(".")[0] for r in results]
        expected = case["topic"]
        top1 += topics[:1] == [expected]
        top3 += expected in topics
        empty += not topics
        if expected not in topics:
            print(f"{case['task_id']} expected {expected}, got {topics}")
    print(f"n={len(cases)} top1={top1} top3={top3} empty={empty}")


if __name__ == "__main__":
    main()
