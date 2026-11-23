"""Count tests per file from JUnit XML (location-independent helper)."""
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def counts():
    t = ET.parse(str(REPO_ROOT / "reports" / "quality" / "junit.xml"))
    by_file = Counter()
    for c in t.getroot().iter("testcase"):
        by_file[c.get("classname", "?")] += 1
    unit = sum(v for k, v in by_file.items() if ".unit." in k)
    return dict(by_file), unit, sum(by_file.values()) - unit


def main():
    by_file, unit, integ = counts()
    print("total:", unit + integ)
    for k in sorted(by_file):
        print(" ", k, by_file[k])
    print("unit:", unit, "integration:", integ)


if __name__ == "__main__":
    sys.exit(main())
