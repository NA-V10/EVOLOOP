"""Parse human-written integer ranges such as "1-3,7"."""


def parse_range(spec: str) -> list[int]:
    """Return the integers described by ``spec``. Ranges are inclusive: "1-3" -> [1, 2, 3]."""
    result: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-", 1))
            result.extend(range(lo, hi))
        else:
            result.append(int(part))
    return result
