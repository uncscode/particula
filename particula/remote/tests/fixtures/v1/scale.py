"""Private, reviewed example. Scale one synthetic value."""

import sys
from pathlib import Path

if __name__ == "__main__":
    value = float(Path("value.txt").read_text(encoding="utf-8"))
    Path("result.txt").write_text(
        str(value * float(sys.argv[1])), encoding="utf-8"
    )
    print("Scaled one value")
