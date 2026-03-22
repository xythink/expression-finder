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
    '8 - 1 - 5'
"""

from fractions import Fraction
from itertools import product as iprod
from typing import Union, Optional, List


# ── Expression Tree ──────────────────────────────────────────────────────────

class Num:
    """Leaf node: a literal number like '8' or '111'."""
    __slots__ = ('text', 'val')

    def __init__(self, text: str, val: Fraction):
        self.text, self.val = text, val


class Op:
    """Binary operation node: left op right."""
    __slots__ = ('left', 'op', 'right', 'val')

    def __init__(self, left, op: str, right, val: Fraction):
        self.left, self.op, self.right, self.val = left, op, right, val


Expr = Union[Num, Op]

# Precedence table for minimal-parenthesization
_PREC = {'+': 1, '-': 1, '*': 2, '/': 2, '**': 3}


def to_str(node: Expr) -> str:
    """Convert expression tree to string with minimal parentheses.

    Examples:
        Op(Op(1,+,1), +, 1)  →  "1 + 1 + 1"   (not "((1+1)+1)")
        Op(a, *, Op(b,+,c))  →  "a * (b + c)"  (parens needed)
        Op(a, **, Op(b,**,c)) → "a**b**c"       (right-associative, no parens)
    """
    if isinstance(node, Num):
        return node.text
    left = _wrap(node.left, node.op, is_right=False)
    right = _wrap(node.right, node.op, is_right=True)
    sep = '' if node.op == '**' else ' '
    return f"{left}{sep}{node.op}{sep}{right}"


def _wrap(child: Expr, parent_op: str, is_right: bool) -> str:
    """Add parentheses around child only when precedence/associativity demands."""
    s = to_str(child)
    if isinstance(child, Num):
        return s
    cp, pp = _PREC[child.op], _PREC[parent_op]
    need = (
        cp < pp                                                    # lower precedence
        or (cp == pp and parent_op == '**' and not is_right)       # ** right-assoc
        or (cp == pp and is_right and parent_op in ('-', '/'))     # a-(b±c), a/(b*/c)
    )
    return f"({s})" if need else s


# ── Helpers ──────────────────────────────────────────────────────────────────

def _gen_bases(digits: List[int], max_len: int) -> list:
    """Generate all numbers by concatenating available digits up to max_len.

    Example: digits=[1,5], max_len=2  →  [('1',1), ('5',5), ('11',11), ('15',15), ('51',51), ('55',55)]
    """
    ds = [str(d) for d in sorted(set(digits))]
    bases = []
    for length in range(1, max_len + 1):
        for combo in iprod(ds, repeat=length):
            text = ''.join(combo)
            if len(text) > 1 and text[0] == '0':
                continue  # skip leading zeros: "01", "001"
            bases.append((text, Fraction(int(text))))
    return bases


def _get_ops(operators: List[str]) -> list:
    """Extract binary operators. * also enables ** (exponentiation)."""
    ops = [o for o in ('+', '-', '*', '/') if o in operators]
    if '*' in operators:
        ops.append('**')
    return ops


def _apply(a: Fraction, op: str, b: Fraction) -> Optional[Fraction]:
    """Safely compute a op b. Returns None for invalid operations."""
    try:
        if op == '+':  return a + b
        if op == '-':  return a - b
        if op == '*':  return a * b
        if op == '/':  return a / b if b != 0 else None
        if op == '**':
            if b < 0 or b.denominator != 1:
                return None   # integer non-negative exponents only
            bi = int(b)
            if bi > 20:
                return None   # cap to prevent astronomical numbers
            return a ** bi
    except (OverflowError, ValueError, ZeroDivisionError):
        return None
    return None


# ── Meet-in-the-Middle Target Check ─────────────────────────────────────────

def _reverse_right(target: Fraction, left: Fraction, op: str) -> Optional[Fraction]:
    """Solve: target = left op x  →  x = ?"""
    try:
        if op == '+':  return target - left
        if op == '-':  return left - target
        if op == '*':  return target / left if left != 0 else None
        if op == '/':  return left / target if target != 0 else None
        if op == '**':
            # target = left ** x → x = log_left(target), hard to invert cleanly
            return None
    except (OverflowError, ValueError, ZeroDivisionError):
        return None
    return None


def _reverse_left(target: Fraction, right: Fraction, op: str) -> Optional[Fraction]:
    """Solve: target = x op right  →  x = ?"""
    try:
        if op == '+':  return target - right
        if op == '-':  return target + right
        if op == '*':  return target / right if right != 0 else None
        if op == '/':  return target * right
        if op == '**':
            # target = x ** right → x = target^(1/right)
            if right.denominator != 1 or right <= 0 or right > 20:
                return None
            ri = int(right)
            if target < 0:
                return None
            if target == 0:
                return Fraction(0)
            # Try integer root
            t = float(target)
            root = round(t ** (1.0 / ri))
            for candidate in (root - 1, root, root + 1):
                if candidate >= 0 and Fraction(int(candidate)) ** ri == target:
                    return Fraction(int(candidate))
            return None
    except (OverflowError, ValueError, ZeroDivisionError):
        return None
    return None


def _mitm_check(known: dict, ops: list, target: Fraction, parens_ok: bool) -> Optional[str]:
    """Meet-in-the-middle: find target = a op b where a, b ∈ known. O(N·|ops|)."""
    for va, ea in known.items():
        for op in ops:
            # Case 1: target = ea op ?
            vb = _reverse_right(target, va, op)
            if vb is not None and vb in known and _apply(va, op, vb) == target:
                node = Op(ea, op, known[vb], target)
                s = to_str(node)
                if parens_ok or '(' not in s:
                    return s

            # Case 2: target = ? op ea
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
    tf = Fraction(target)
    ops = _get_ops(operators)
    parens_ok = '(' in operators and ')' in operators
    bases = _gen_bases(digits, max_digit_len)

    # --- Layer 0: base numbers ---
    known = {}  # {Fraction_value: Expr}
    for text, val in bases:
        if val not in known:
            known[val] = Num(text, val)

    if tf in known:
        return to_str(known[tf])

    # Non-shortest: quick meet-in-the-middle before heavy BFS
    if not shortest:
        r = _mitm_check(known, ops, tf, parens_ok)
        if r:
            return r

    # --- BFS: expand layer by layer ---
    # layers[d] = {val: Expr} for values first reachable at exactly d operations
    layers = {0: dict(known)}
    MAX_DEPTH = 3       # expand up to 3 layers (+ MITM gives effective depth 4)
    LAYER_CAP = 15000   # cap per layer to bound memory/time
    VALUE_CAP = Fraction(10 ** 7)

    for depth in range(1, MAX_DEPTH + 1):
        nxt = {}        # new values at this depth
        hits = []       # target-matching expressions (for shortest mode)

        # Combine layers[i] × layers[j] where i + j == depth - 1
        # This ensures the result requires exactly `depth` operations
        for i in range(depth):
            j = depth - 1 - i
            if j not in layers:
                continue
            li, lj = layers[i], layers[j]

            for va, ea in li.items():
                for vb, eb in lj.items():
                    for op in ops:
                        res = _apply(va, op, vb)
                        if res is None or abs(res) > VALUE_CAP:
                            continue

                        node = Op(ea, op, eb, res)

                        # Target found
                        if res == tf:
                            s = to_str(node)
                            if parens_ok or '(' not in s:
                                if not shortest:
                                    return s
                                hits.append(s)
                            continue

                        # Skip duplicates; skip if parens needed but unavailable
                        if res in known or res in nxt:
                            continue
                        if not parens_ok and '(' in to_str(node):
                            continue

                        nxt[res] = node

        if hits:
            return min(hits, key=len)

        # Prune oversized layers: keep values closest to target
        if len(nxt) > LAYER_CAP:
            nxt = dict(sorted(nxt.items(), key=lambda kv: abs(kv[0] - tf))[:LAYER_CAP])

        layers[depth] = nxt
        known.update(nxt)

        # Non-shortest: MITM gives one more effective depth for free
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
        ([2],       ['*', '(', ')'], 8),              # 2**3 → needs ** from *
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

    # Shortest mode comparison
    print("=== Shortest Mode ===\n")
    for mode in [False, True]:
        r = find_expression([1, 5, 8], ['+', '-', '*', '/', '(', ')'], 7, shortest=mode)
        print(f"  shortest={mode}: {r}")
