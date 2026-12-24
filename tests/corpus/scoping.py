"""Name resolution corner cases. Prints a transcript that must not change."""
from __future__ import annotations

import asyncio
import functools
import json as js

x = "global x"
batch = "a global that looks like a decoy name"


def closures():
    count = 0
    log = []

    def bump(by=1):
        nonlocal count
        count += by
        log.append(count)
        return count

    bump()
    bump(by=5)
    return count, log


def shadowing(x):
    inner = [x for x in range(3)]
    return x, inner, (lambda x, y=x: (x, y))(x=9), {k: v for k, v in zip("ab", inner)}


def uses_global():
    global x
    before = x
    x = "changed"
    return before, x, batch


def class_body():
    label = "outer"

    class Box:
        other = label
        label = "class"
        values = [n for n in range(3)]

        def read(self):
            return label, self.label, self.other

    return Box


def walrus(data):
    found = [last := item for item in data if item]
    return found, last


def signature(a, /, b, *rest, key=1, **extra):
    a = a + 1
    return a, b, rest, key, extra


class Base:
    def __init__(self, value):
        self.value = value

    def __eq__(self, other):
        return isinstance(other, Base) and self.value == other.value

    def describe(self, prefix="base"):
        return f"{prefix}:{self.value!r:>6}"


class Child(Base):
    __secret = 7

    def __init__(self, value, *, scale=2):
        super().__init__(value * scale)
        self.__hidden = value

    def describe(self, prefix="child"):
        return super().describe(prefix=prefix) + str(self.__hidden + self.__secret)

    @property
    def doubled(self):
        return self.value * 2

    @classmethod
    def make(cls, value):
        return cls(value, scale=1)


def errors():
    out = []
    for value in ("1", "x", None):
        try:
            out.append(int(value))
        except (ValueError, TypeError) as err:
            out.append(type(err).__name__)
        else:
            out.append("ok")
        finally:
            out.append("done")
    return out


def peeking(alpha, beta=2):
    gamma = alpha + beta
    return sorted(locals().items()), eval("alpha * gamma")


def outer_of_eval():
    secret = 41

    def inner():
        return eval("secret + 1", {}, {"secret": secret})

    return inner()


def frees_argument():
    class Tracked:
        def __del__(self):
            events.append("freed")

    events = []

    def consume(item):
        item = None
        events.append("after")
        return item

    consume(Tracked())
    return events


def generator(limit):
    received = []
    while len(received) < limit:
        got = yield len(received)
        received.append(got)
    return received


def drive():
    gen = generator(2)
    seen = [next(gen), gen.send("a")]
    try:
        gen.send("b")
    except StopIteration as stop:
        seen.append(stop.value)
    return seen


async def agen(n):
    for i in range(n):
        await asyncio.sleep(0)
        yield i


async def consume():
    return [i * 10 async for i in agen(3) if i]


def decorated(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        result = fn(*args, **kwargs)
        return wrapper.__name__, result

    return wrapper


@decorated
def named(first, second="two"):
    """Keeps its docstring."""
    import os.path
    from collections import OrderedDict as OD

    return os.path.join(first, second), list(OD(a=1))


def deletes(value):
    temp = value
    del temp
    try:
        return temp
    except UnboundLocalError:
        return "gone"


print(closures())
print(shadowing("arg"))
print(uses_global(), x)
try:
    class_body()
except NameError as error:
    print("NameError", type(error).__name__)
print(walrus([0, 1, 0, 3]))
print(signature(1, 2, 3, key=4, a="kw", b2=5))
print(Child(3).describe(), Child.make(value=3).doubled, Child(3) == Child(value=3))
print(errors(), peeking(1), outer_of_eval(), frees_argument(), drive())
print(asyncio.run(consume()))
print(named("one", second="2"), named.__doc__, named.__annotations__, signature.__name__)
print(deletes(1), js.dumps({"k": [1, 2]}))
