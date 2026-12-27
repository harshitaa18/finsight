"""Safe calculator tool. LLMs are unreliable at multi-step arithmetic (margins, ratios,
growth rates), so the agent writes an expression and we evaluate it exactly.
Implemented with Python's AST, whitelisting numeric literals and arithmetic operators only:
no names, calls or attributes, so it cannot execute arbitrary code (unlike eval()).
"""
import ast
import operator as op

_BIN = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.Pow: op.pow, ast.Mod: op.mod}
_UN = {ast.USub: op.neg, ast.UAdd: op.pos}


class CalcError(ValueError):
    pass


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise CalcError("exponent too large")
        return _BIN[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UN:
        return _UN[type(node.op)](_eval(node.operand))
    raise CalcError(f"unsupported expression element: {type(node).__name__}")


def calculate(expression: str) -> float:
    """Evaluate e.g. '(5363 - 4869) / 4869 * 100'. Accepts thousands separators and $."""
    expr = expression.replace(",", "").replace("$", "").strip()
    if len(expr) > 500:
        raise CalcError("expression too long")
    try:
        return float(_eval(ast.parse(expr, mode="eval")))
    except ZeroDivisionError as e:
        raise CalcError("division by zero") from e
    except SyntaxError as e:
        raise CalcError(f"invalid expression: {expression!r}") from e
