#!/usr/bin/env python
# /// script
# dependencies = []
# ///
"""Literals, conditions and control flow. Prints a transcript that must not change."""
import dataclasses
import enum
import inspect
import typing

__version__ = "1.2.3"


class Color(enum.Enum):
    RED = 1
    BLUE = "blue"


@dataclasses.dataclass(order=True)
class Point:
    x: int
    y: "int" = 0
    tags: typing.List[str] = dataclasses.field(default_factory=list)


class Truthy:
    """Records each truth test, so evaluation order and count are visible."""

    log = []

    def __init__(self, name, value):
        self.name, self.value = name, value

    def __bool__(self):
        self.log.append(self.name)
        return self.value


def conditions():
    results = []
    for a in (True, False):
        for b in (True, False):
            for c in (True, False):
                t = [Truthy("a", a), Truthy("b", b), Truthy("c", c)]
                if t[0] and (t[1] or t[2]):
                    results.append("then")
                elif t[1] and not t[2]:
                    results.append("elif")
                else:
                    results.append("else")
                results.append("yes" if t[0] or t[2] else "no")
                results.append((t[0] and t[1]).name)
    return results, Truthy.log


def matching(value):
    match value:
        case 0 | 1:
            return "small"
        case "text":
            return "text"
        case Color.RED:
            return "red"
        case Point(x=0, y=y):
            return ("on axis", y)
        case [first, *rest]:
            return (first, rest)
        case {"key": found, **others}:
            return (found, others)
        case int() as number if number > 100:
            return ("big", number)
        case _:
            return None


def strings():
    name = "wörld"
    width = 10
    return [
        "# not a comment", 'quote " and \' {braces} %s' % name, "tab\t\n\\", "\ud800".encode("utf-8", "surrogatepass"),
        f"{name!r:>{width}} {{literal}} {width:05d} {name=}", b"\x00\xffbytes", "héllo", "", "a", """multi
line""", "sum" "mary", rb"\d", "ab" * 3, "{}-{}".format("left", "right"), "comma, separated".split(", "),
    ]


def numbers():
    return [0, -1, 2**70, 10**9, 1_000_000, 0xFF, 1.5, 1e309, 2j, True, 5 .bit_length(), -7 // 2, [1, 2, 3][-1], 2**-1]


def loops(limit=3):
    n, seen = 0, []
    while n < limit and seen.count(n) == 0:
        seen.append(n)
        n += 1
    else:
        seen.append("else")
    for i in range(10):
        if i % 2 or i == 4:
            continue
        if i > 6:
            break
        seen.append(i)
    return seen


if __name__ == "__main__":
    print(conditions())
    for case in (0, "text", Color.RED, Point(0, 5), [1, 2, 3], {"key": 1, "z": 2}, 500, 50):
        print(matching(case))
    print(strings())
    print(numbers())
    print(loops(), loops(limit=1))
    print(Color("blue"), Point(1) < Point(2, tags=["t"]), Point(1, 2), dataclasses.fields(Point)[1].type)
    print(inspect.signature(loops), Truthy.__doc__, __doc__, __version__)
