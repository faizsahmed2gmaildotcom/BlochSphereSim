"""Safe parsing and evaluation of dynamic `upper-bound` formulas."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Callable, Mapping


_NUMBER = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@dataclass(frozen=True)
class UpperBoundRule:
    """One parsed dynamic upper-bound expression and its config dependencies."""

    expression: str
    dependencies: tuple[str, ...]
    compute: Callable[[Mapping[str, float]], float]


def parseUpperBound(expression: str) -> UpperBoundRule:
    """Parse and validate one safe arithmetic expression with config references."""
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("'upper-bound' must be a non-empty string")
    parser = _Parser(_tokenize(expression))
    compute, dependencies = parser.parse()
    return UpperBoundRule(expression, dependencies, compute)


def _tokenize(expression: str) -> list[tuple[str, object]]:
    """Split an expression into numbers, config references, operators, and parentheses."""
    tokens: list[tuple[str, object]] = []
    index = 0
    length = len(expression)
    while index < length:
        character = expression[index]
        if character.isspace():
            index += 1
            continue
        if character.isdigit() or (
            character == "." and index + 1 < length and expression[index + 1].isdigit()
        ):
            match = _NUMBER.match(expression, index)
            if match is None:
                raise ValueError(f"invalid number at position {index}")
            value = float(match.group())
            if not math.isfinite(value):
                raise ValueError(f"number must be finite: '{match.group()}'")
            tokens.append(("number", value))
            index = match.end()
            continue
        if character.isalpha() or character == "_":
            match = _IDENTIFIER.match(expression, index)
            assert match is not None
            name = match.group()
            index = match.end()
            if name == "abs":
                tokens.append(("abs", name))
                continue
            if index < length and expression[index] == ".":
                second = _IDENTIFIER.match(expression, index + 1)
                if second is None:
                    raise ValueError(f"invalid config reference after '{name}.'")
                tokens.append(("ref", f"{name}.{second.group()}"))
                index = second.end()
                continue
            raise ValueError(f"unsupported identifier '{name}'")
        if character in "+-*/()":
            tokens.append((character, character))
            index += 1
            continue
        raise ValueError(f"unexpected character {character!r}")
    return tokens


class _Parser:
    """Recursive-descent parser producing an evaluator closure and reference list."""

    def __init__(self, tokens: list[tuple[str, object]]) -> None:
        """Store the token stream and start at its first token."""
        self.tokens = tokens
        self.position = 0
        self.references: list[str] = []

    def parse(self) -> tuple[Callable[[Mapping[str, float]], float], tuple[str, ...]]:
        """Parse the whole expression and return its evaluator and dependencies."""
        if not self.tokens:
            raise ValueError("expression is empty")
        compute = self.parseExpression()
        if self.position != len(self.tokens):
            token = self.tokens[self.position]
            raise ValueError(f"unexpected token '{token[1]}'")
        return compute, tuple(dict.fromkeys(self.references))

    def parseExpression(self) -> Callable[[Mapping[str, float]], float]:
        """Parse a sum or difference of terms."""
        compute = self.parseTerm()
        while self._peek() in ("+", "-"):
            operator = self._advance()[0]
            right = self.parseTerm()
            if operator == "+":
                left = compute
                compute = lambda values, left=left, right=right: left(values) + right(values)
            else:
                left = compute
                compute = lambda values, left=left, right=right: left(values) - right(values)
        return compute

    def parseTerm(self) -> Callable[[Mapping[str, float]], float]:
        """Parse a product or quotient of unary expressions."""
        compute = self.parseUnary()
        while self._peek() in ("*", "/"):
            operator = self._advance()[0]
            right = self.parseUnary()
            if operator == "*":
                left = compute
                compute = lambda values, left=left, right=right: left(values) * right(values)
            else:
                left = compute
                compute = lambda values, left=left, right=right: left(values) / right(values)
        return compute

    def parseUnary(self) -> Callable[[Mapping[str, float]], float]:
        """Parse a leading sign or a primary expression."""
        if self._peek() == "+":
            self._advance()
            return self.parseUnary()
        if self._peek() == "-":
            self._advance()
            inner = self.parseUnary()
            return lambda values, inner=inner: -inner(values)
        return self.parsePrimary()

    def parsePrimary(self) -> Callable[[Mapping[str, float]], float]:
        """Parse a number, config reference, `abs(...)`, or parenthesized expression."""
        if self.position >= len(self.tokens):
            raise ValueError("unexpected end of expression")
        kind, value = self._advance()
        if kind == "number":
            number = float(value)
            return lambda _values, number=number: number
        if kind == "ref":
            config_id = str(value)
            self.references.append(config_id)
            return lambda values, config_id=config_id: values[config_id]
        if kind == "abs":
            self._expect("(")
            inner = self.parseExpression()
            self._expect(")")
            return lambda values, inner=inner: abs(inner(values))
        if kind == "(":
            inner = self.parseExpression()
            self._expect(")")
            return inner
        raise ValueError(f"unexpected token '{value}'")

    def _peek(self) -> str | None:
        """Return the current token kind without consuming it."""
        if self.position >= len(self.tokens):
            return None
        return self.tokens[self.position][0]

    def _advance(self) -> tuple[str, object]:
        """Consume and return the current token."""
        token = self.tokens[self.position]
        self.position += 1
        return token

    def _expect(self, kind: str) -> None:
        """Consume a required token kind or raise a parse error."""
        if self._peek() != kind:
            found = "end of expression" if self.position >= len(self.tokens) else f"'{self.tokens[self.position][1]}'"
            raise ValueError(f"expected '{kind}', got {found}")
        self._advance()
