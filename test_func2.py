"""
Expression Finder
=================
Given available digits and operators, construct an arithmetic expression
that evaluates to a target number.

Rules:
- Each digit/operator can be used multiple times (not all must be used)
- Digits can be concatenated: 1 → 11, 111 (controlled by max_digit_len)
- Operators can be combined: * → ** (exponentiation)
- Negative exponents are not considered

Usage:
    >>> find_expression([1, 5, 8], ['-', '+', '(', ')'], 2)
    '1 + 1'
"""

from fractions import Fraction
from itertools import product as iprod
from typing import Union, Optional, List


# ── Expression Tree ──────────────────────────────────────────────────────────

class Num:
    """Leaf node: a literal number like '8' or '111'."""
    __slots__ = ('text', 'val')

    def __init__(self, text: str, val):
        self.text, self.val = text, val


class Op:
    """Binary operation node: left op right."""
    __slots__ = ('left', 'op', 'right', 'val')

    def __init__(self, left, op: str, right, val):
        self.left, self.op, self.right, self.val = left, op, right, val


Expr = Union[Num, Op]

# Operator precedence for minimal parenthesization
_PREC = {'+': 1, '-': 1, '*': 2, '/': 2, '**': 3}


def to_str(node: Expr) -> str:
    """Convert expression tree to string with minimal parentheses.

    Examples:
        Op(Op(1,+,1), +, 1)   →  "1 + 1 + 1"   (not "((1+1)+1)")
        Op(a, *, Op(b,+,c))   →  "a * (b + c)"  (parens required)
        Op(a, **, Op(b,**,c))  →  "a**b**c"      (right-assoc, no parens)
    """
    if isinstance(node, Num):
        return node.text
    left = _wrap(node.left, node.op, is_right=False)
    right = _wrap(node.right, node.op, is_right=True)
    sep = '' if node.op == '**' else ' '
    return f"{left}{sep}{node.op}{sep}{right}"


def _wrap(child: Expr, parent_op: str, is_right: bool) -> str:
    """Add parentheses only when precedence/associativity demands it."""
    s = to_str(child)
    if isinstance(child, Num):
        return s
    cp, pp = _PREC[child.op], _PREC[parent_op]
    need = (
        cp < pp                                                    # lower prec child
        or (cp == pp and parent_op == '**' and not is_right)       # ** right-assoc
        or (cp == pp and is_right and parent_op in ('-', '/'))     # a-(b±c), a/(b*/c)
    )
    return f"({s})" if need else s


# ── Arithmetic ───────────────────────────────────────────────────────────────
# Use int for +, -, *, **. Use Fraction only when division yields a non-integer.
# This makes 95%+ of operations use fast native int arithmetic.

_VALUE_LIMIT = 10 ** 7  # prune values beyond this magnitude


def _apply(a, op: str, b):
    """Compute a op b. Returns int, Fraction, or None (invalid)."""
    try:
        if op == '+':  return a + b
        if op == '-':  return a - b
        if op == '*':  return a * b
        if op == '/':
            if b == 0:
                return None
            # Fast path: exact integer division
            if isinstance(a, int) and isinstance(b, int):
                q, r = divmod(a, b)
                return q if r == 0 else Fraction(a, b)
            return Fraction(a) / Fraction(b)
        if op == '**':
            if isinstance(b, Fraction):
                if b.denominator != 1 or b < 0:
                    return None
                b = int(b)
            if not isinstance(b, int) or b < 0 or b > 20:
                return None
            return a ** b if isinstance(a, int) else Fraction(a) ** b
    except (OverflowError, ValueError, ZeroDivisionError):
        return None
    return None


def _val_ok(v) -> bool:
    """Check if value is within search bounds."""
    return v is not None and abs(v) <= _VALUE_LIMIT


# ── Helpers ──────────────────────────────────────────────────────────────────

def _gen_bases(digits: List[int], max_len: int) -> list:
    """Generate all numbers by concatenating available digits up to max_len.

    Example: digits=[1,5], max_len=2
      → [('1',1), ('5',5), ('11',11), ('15',15), ('51',51), ('55',55)]
    """
    ds = [str(d) for d in sorted(set(digits))]
    bases = []
    for length in range(1, max_len + 1):
        for combo in iprod(ds, repeat=length):
            text = ''.join(combo)
            if len(text) > 1 and text[0] == '0':
                continue  # skip leading zeros
            bases.append((text, int(text)))
    return bases


def _get_ops(operators: List[str]) -> list:
    """Extract binary operators. * also enables ** (exponentiation)."""
    ops = [o for o in ('+', '-', '*', '/') if o in operators]
    if '*' in operators:
        ops.append('**')
    return ops


# ── Meet-in-the-Middle ───────────────────────────────────────────────────────

def _reverse_right(target, left, op: str):
    """Solve: target = left op x  →  x = ?"""
    try:
        if op == '+':  return target - left
        if op == '-':  return left - target
        if op == '*':
            if left == 0:
                return None
            if isinstance(target, int) and isinstance(left, int):
                q, r = divmod(target, left)
                return q if r == 0 else Fraction(target, left)
            return Fraction(target) / Fraction(left)
        if op == '/':
            if target == 0:
                return None
            if isinstance(left, int) and isinstance(target, int):
                q, r = divmod(left, target)
                return q if r == 0 else Fraction(left, target)
            return Fraction(left) / Fraction(target)
        if op == '**':
            return None  # log inversion is unreliable
    except (OverflowError, ValueError, ZeroDivisionError):
        return None
    return None


def _reverse_left(target, right, op: str):
    """Solve: target = x op right  →  x = ?"""
    try:
        if op == '+':  return target - right
        if op == '-':  return target + right
        if op == '*':
            if right == 0:
                return None
            if isinstance(target, int) and isinstance(right, int):
                q, r = divmod(target, right)
                return q if r == 0 else Fraction(target, right)
            return Fraction(target) / Fraction(right)
        if op == '/':
            return target * right if isinstance(target, int) and isinstance(right, int) \
                else Fraction(target) * Fraction(right)
        if op == '**':
            # target = x ** right  →  x = target^(1/right)
            ri = int(right) if isinstance(right, int) else (
                int(right) if isinstance(right, Fraction) and right.denominator == 1 else None
            )
            if ri is None or ri <= 0 or ri > 20:
                return None
            if target == 0:
                return 0
            if target < 0:
                return None
            # Try integer root by approximation
            t = float(target)
            root = round(t ** (1.0 / ri))
            for c in (root - 1, root, root + 1):
                if c >= 0 and c ** ri == target:
                    return c
            return None
    except (OverflowError, ValueError, ZeroDivisionError):
        return None
    return None


def _mitm_check(known: dict, ops: list, target, parens_ok: bool) -> Optional[str]:
    """Meet-in-the-middle: check if target = a op b for known a, b.  O(N·|ops|)."""
    for va, ea in known.items():
        for op in ops:
            # target = ea op ?
            vb = _reverse_right(target, va, op)
            if vb is not None and vb in known and _apply(va, op, vb) == target:
                node = Op(ea, op, known[vb], target)
                s = to_str(node)
                if parens_ok or '(' not in s:
                    return s

            # target = ? op ea
            vb = _reverse_left(target, va, op)
            if vb is not None and vb in known and _apply(vb, op, va) == target:
                node = Op(known[vb], op, ea, target)
                s = to_str(node)
                if parens_ok or '(' not in s:
                    return s
    return None


# ── Main Algorithm ───────────────────────────────────────────────────────────

def find_expression(
    digits: List[int],
    operators: List[str],
    target: Union[int, float],
    max_digit_len: int = 3,
    shortest: bool = False,
) -> Optional[str]:
    """
    Find an arithmetic expression from digits & operators that equals target.

    Args:
        digits:        available digits, subset of 0-9       (e.g. [1, 5, 8])
        operators:     available operators from +-*/ ()       (e.g. ['+', '-', '(', ')'])
        target:        target number                          (e.g. 2)
        max_digit_len: max concatenated digit length          (default 3: 1→111)
        shortest:      minimize expression string length      (default False)

    Returns:
        Expression string (e.g. "8 - 1 - 5") or None if not found.
    """
    # Progressive base expansion: for large digit sets (>4 unique digits),
    # try 1-digit bases first, then 2-digit, then 3-digit.
    # This avoids the N²·|ops| blowup from 999 bases when only 10 are needed.
    # Skip for shortest mode (needs full search space for global optimum).
    n_unique = len(set(digits))
    if n_unique > 4 and max_digit_len > 1 and not shortest:
        for ml in range(1, max_digit_len + 1):
            r = _find_core(digits, operators, target, ml, shortest)
            if r is not None:
                return r
        return None
    return _find_core(digits, operators, target, max_digit_len, shortest)


def _find_core(
    digits: List[int],
    operators: List[str],
    target: Union[int, float],
    max_digit_len: int,
    shortest: bool,
) -> Optional[str]:
    """Core search algorithm: BFS + MITM."""
    # Normalize target: int stays int, float→Fraction for exact comparison
    tf = target if isinstance(target, int) else Fraction(target).limit_denominator(10**9)
    ops = _get_ops(operators)
    parens_ok = '(' in operators and ')' in operators
    bases = _gen_bases(digits, max_digit_len)

    # --- Layer 0: base numbers ---
    known = {}  # {value: Expr}
    for text, val in bases:
        if val not in known:
            known[val] = Num(text, val)

    if tf in known:
        return to_str(known[tf])

    # Quick MITM before heavy BFS (non-shortest mode)
    if not shortest:
        r = _mitm_check(known, ops, tf, parens_ok)
        if r:
            return r

    # --- BFS: expand layer by layer ---
    # layers[d] = {val: Expr} for values first reachable with exactly d operations
    layers = {0: dict(known)}
    MAX_DEPTH = 3
    LAYER_CAP = 15000

    for depth in range(1, MAX_DEPTH + 1):
        nxt = {}
        hits = []

        # Combine layers[i] × layers[j] where i + j == depth - 1
        for i in range(depth):
            j = depth - 1 - i
            if j not in layers:
                continue
            li, lj = layers[i], layers[j]

            for va, ea in li.items():
                for vb, eb in lj.items():
                    for op in ops:
                        res = _apply(va, op, vb)
                        if not _val_ok(res):
                            continue

                        if res == tf:
                            node = Op(ea, op, eb, res)
                            s = to_str(node)
                            if parens_ok or '(' not in s:
                                if not shortest:
                                    return s
                                hits.append(s)
                            continue

                        if res in known or res in nxt:
                            continue
                        if not parens_ok:
                            node = Op(ea, op, eb, res)
                            if '(' in to_str(node):
                                continue
                            nxt[res] = node
                        else:
                            nxt[res] = Op(ea, op, eb, res)

        if hits:
            return min(hits, key=len)

        # Prune oversized layers: keep values closest to target
        if len(nxt) > LAYER_CAP:
            tf_float = float(tf)
            nxt = dict(sorted(nxt.items(), key=lambda kv: abs(float(kv[0]) - tf_float))[:LAYER_CAP])

        layers[depth] = nxt
        known.update(nxt)

        # MITM after expansion: effectively +1 depth for free
        if not shortest:
            r = _mitm_check(known, ops, tf, parens_ok)
            if r:
                return r

    return None


# ── Demo & Verification ─────────────────────────────────────────────────────

if __name__ == '__main__':
    tests = [
        ([1, 5, 8], ['-', '+', '(', ')'], 2),
        ([1, 5, 8], ['+', '-', '*', '/', '(', ')'], 10),
        ([1, 5, 8], ['+', '-', '*', '/', '(', ')'], 100),
        ([1, 5, 8], ['+', '-', '*', '/', '(', ')'], 0),
        ([2, 3],    ['+', '*', '(', ')'], 12),
        ([1],       ['+', '-', '(', ')'], 0),
        ([2],       ['*', '(', ')'], 8),
        ([1, 5, 8], ['+', '-', '*', '/', '(', ')'], 7),
        ([3, 7],    ['+', '-', '*', '/', '(', ')'], 100),
    ]

    print("=== Expression Finder Demo ===\n")
    for digits, ops, target in tests:
        result = find_expression(digits, ops, target)
        if result is not None:
            computed = eval(result)
            status = '✓' if computed == target else f'✗ (got {computed})'
        else:
            status = '– (no solution found)'
        print(f"  digits={digits}, ops={ops}, target={target}")
        print(f"    → {result}  {status}\n")

    print("=== Shortest Mode ===\n")
    for mode in [False, True]:
        r = find_expression([1, 5, 8], ['+', '-', '*', '/', '(', ')'], 7, shortest=mode)
        print(f"  shortest={mode}: {r}")
