"""Запуск SMT-решателя и разбор его ответов (для test/check_smt.py)."""
import os
from fractions import Fraction


def sexprs(text):
    """Мини-разбор S-выражений: список токенов/вложенных списков."""
    toks = text.replace("(", " ( ").replace(")", " ) ").split()
    stack = [[]]
    for t in toks:
        if t == "(":
            stack.append([])
        elif t == ")":
            done = stack.pop()
            stack[-1].append(done)
        else:
            stack[-1].append(t)
    return stack[0]


def value(e):
    """Число из ответа решателя: 1.5, (- 2.0), (/ 3.0 4.0), (- (/ 1 3))."""
    if isinstance(e, str):
        return Fraction(e)
    op, *args = e
    if op == "-" and len(args) == 1:
        return -value(args[0])
    if op == "/":
        return value(args[0]) / value(args[1])
    raise ValueError(f"не число: {e}")


def solver_cmd(solver, path):
    """z3 / cvc5 / путь к бинарнику. cvc5 проверялся только по документации."""
    if os.path.basename(solver).startswith("cvc5"):
        return [solver, "--lang=smt2", "--produce-models", path]
    return [solver, path]

