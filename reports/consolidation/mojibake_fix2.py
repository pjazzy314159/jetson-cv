"""Repair leftover mixed runs: per-char byte mapping, then UTF-8 decode."""
import io

p = r"E:\LAB\jetson-cv\README.md"
t = io.open(p, encoding="utf-8-sig").read()


def fix_run(run):
    buf = bytearray()
    for c in run:
        try:
            b = c.encode("cp1252")
            if len(b) == 1:
                buf += b
                continue
        except UnicodeEncodeError:
            pass
        o = ord(c)
        if o < 256:
            buf.append(o)
        else:
            buf += c.encode("utf-8")
    return bytes(buf).decode("utf-8")


out, i, n = [], 0, 0
while i < len(t):
    if ord(t[i]) > 127:
        j = i
        while j < len(t) and ord(t[j]) > 127:
            j += 1
        run = t[i:j]
        try:
            fixed = fix_run(run)
            assert all(not (ord(c) < 32) for c in fixed)
            if fixed != run:
                n += 1
            out.append(fixed)
        except Exception:
            out.append(run)
        i = j
    else:
        out.append(t[i])
        i += 1
io.open(p, "w", encoding="utf-8", newline="").write("".join(out))
print("fixed runs:", n)
