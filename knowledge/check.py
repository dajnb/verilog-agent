"""Check the published library using installed Icarus and Yosys, without network access."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from build import DEST


def main():
    rows = [json.loads(line) for line in DEST.read_text().splitlines()]
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "blocks.v"
        path.write_text(
            "\n".join(
                row["rtl"].replace("module example(", f"module block_{i}(", 1)
                for i, row in enumerate(rows)
            )
        )
        subprocess.run(
            ["iverilog", "-g2012", "-Wall", "-tnull", "blocks.v"], cwd=tmp, check=True
        )
        print(f"Icarus compiled {len(rows)} blocks", flush=True)
        commands = (
            "read_verilog -sv blocks.v; hierarchy -check; proc; opt; check -assert; "
            "synth -noabc; check -assert"
        )
        subprocess.run(["yosys", "-q", "-p", commands], cwd=tmp, check=True)
        print(f"Yosys synthesized {len(rows)} blocks")


if __name__ == "__main__":
    main()
