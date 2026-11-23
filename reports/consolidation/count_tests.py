"""Verify test-count breakdown from JUnit XML (no manual edits)."""
import xml.etree.ElementTree as ET
from collections import Counter

t = ET.parse(r"E:\LAB\jetson-cv\reports\quality\junit.xml")
cases = t.getroot().iter("testcase")
by_file, by_dir = Counter(), Counter()
for c in cases:
    name = c.get("classname", "") + "::" + c.get("name", "")
    by_file[c.get("classname", "?")] += 1
    by_dir["unit" if "unit" in (c.get("classname") or "") else "other"] += 1
print("total:", sum(by_file.values()))
for k in sorted(by_file):
    print(" ", k, by_file[k])
unit = sum(v for k, v in by_file.items() if ".unit." in k or "unit" in k)
print("unit:", unit, "integration:", sum(by_file.values()) - unit)
