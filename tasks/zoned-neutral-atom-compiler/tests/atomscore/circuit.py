"""OpenQASM 2 reader for the task's circuits: gates cz, u1, u2, u3 on qubit registers (FORMAT.md, "Circuits")."""

import re

ONE_QUBIT = ('u1', 'u2', 'u3')
N_PARAMETERS = {'cz': 0, 'u1': 1, 'u2': 2, 'u3': 3}
FUNCTIONS = ('sin', 'cos', 'tan', 'exp', 'ln', 'sqrt')
_NAME = re.compile(r'^([A-Za-z_][A-Za-z0-9_]*)\s*')
_ARG = re.compile(r'^([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\]$')
_TOKEN = re.compile(r'\s*(?:(?P<num>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)|(?P<name>[A-Za-z_][A-Za-z0-9_]*)'
                    r'|(?P<op>[-+*/^(),]))')


def _tokens(text, stmt):
    out = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m:
            raise ValueError('circuit: cannot read the parameters of %r' % stmt[:80])
        if m.group('num') is not None:
            out.append(('num', m.group('num')))
        elif m.group('name') is not None:
            out.append(('name', m.group('name')))
        else:
            out.append(('op', m.group('op')))
        pos = m.end()
    return out


class _Expressions:
    """Syntax check of a comma-separated list of OpenQASM 2 real expressions (the values do not matter here):
        expr   := term (('+' | '-') term)*
        term   := factor (('*' | '/') factor)*
        factor := unary ('^' factor)?
        unary  := ('-' | '+') unary | atom
        atom   := number | 'pi' | function '(' expr ')' | '(' expr ')'
    """

    def __init__(self, tokens, stmt):
        self.t = tokens
        self.i = 0
        self.stmt = stmt

    def _fail(self):
        raise ValueError('circuit: malformed gate parameters in %r' % self.stmt[:80])

    def _peek(self):
        return self.t[self.i] if self.i < len(self.t) else (None, None)

    def _take(self, kind, value=None):
        k, v = self._peek()
        if k != kind or (value is not None and v != value):
            self._fail()
        self.i += 1
        return v

    def count(self):
        """Number of expressions in the list (0 for an empty list)."""
        if not self.t:
            return 0
        n = 1
        self._expr()
        while self._peek() == ('op', ','):
            self.i += 1
            self._expr()
            n += 1
        if self.i != len(self.t):
            self._fail()
        return n

    def _expr(self):
        self._term()
        while self._peek() in (('op', '+'), ('op', '-')):
            self.i += 1
            self._term()

    def _term(self):
        self._factor()
        while self._peek() in (('op', '*'), ('op', '/')):
            self.i += 1
            self._factor()

    def _factor(self):
        self._unary()
        if self._peek() == ('op', '^'):
            self.i += 1
            self._factor()

    def _unary(self):
        if self._peek() in (('op', '-'), ('op', '+')):
            self.i += 1
            self._unary()
            return
        k, v = self._peek()
        if k == 'num':
            self.i += 1
        elif k == 'name' and v == 'pi':
            self.i += 1
        elif k == 'name' and v in FUNCTIONS:
            self.i += 1
            self._take('op', '(')
            self._expr()
            self._take('op', ')')
        elif (k, v) == ('op', '('):
            self.i += 1
            self._expr()
            self._take('op', ')')
        else:
            self._fail()


def _split_parameters(rest, stmt):
    """rest starts with '(': returns (parameter text, text after the matching ')')."""
    depth = 0
    for k, ch in enumerate(rest):
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
            if depth == 0:
                return rest[1:k], rest[k + 1:]
    raise ValueError('circuit: unbalanced parentheses in %r' % stmt[:80])


class Circuit:
    """gates[g] = (name, qubits) for gate id g (the g-th gate statement, from 0);
    order[q] = the gate ids acting on qubit q, in circuit order."""

    def __init__(self, n_qubits, gates):
        self.n_qubits = n_qubits
        self.gates = gates
        self.order = [[] for _ in range(n_qubits)]
        for g, (_, qubits) in enumerate(gates):
            for q in qubits:
                self.order[q].append(g)
        self.n_cz = sum(1 for name, _ in gates if name == 'cz')
        self.n_1q = len(gates) - self.n_cz


def parse_qasm(text):
    text = re.sub(r'//[^\n]*', '', text)
    registers = {}
    n = 0
    gates = []
    for raw in text.split(';'):
        stmt = raw.strip()
        if not stmt:
            continue
        if stmt.startswith('OPENQASM') or stmt.startswith('include'):
            continue
        m = re.match(r'^qreg\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\]$', stmt)
        if m:
            registers[m.group(1)] = (n, int(m.group(2)))
            n += int(m.group(2))
            continue
        m = _NAME.match(stmt)
        if not m:
            raise ValueError('circuit: cannot read statement %r' % stmt[:80])
        name, args = m.group(1), stmt[m.end():]
        if name not in N_PARAMETERS:
            raise ValueError('circuit: unsupported operation %r (only cz, u1, u2, u3)' % name)
        n_params = 0
        if args.startswith('('):
            params, args = _split_parameters(args, stmt)
            n_params = _Expressions(_tokens(params, stmt), stmt).count()
        if n_params != N_PARAMETERS[name]:
            raise ValueError('circuit: %s takes %d parameters, got %d: %r' % (name, N_PARAMETERS[name], n_params,
                                                                           stmt[:80]))
        qubits = []
        for a in args.split(','):
            am = _ARG.match(a.strip())
            if not am or am.group(1) not in registers:
                raise ValueError('circuit: bad operand %r in %r' % (a.strip(), stmt[:80]))
            base, size = registers[am.group(1)]
            if int(am.group(2)) >= size:
                raise ValueError('circuit: index out of range in %r' % stmt[:80])
            qubits.append(base + int(am.group(2)))
        if name == 'cz':
            if len(qubits) != 2 or qubits[0] == qubits[1]:
                raise ValueError('circuit: cz needs two distinct qubits: %r' % stmt[:80])
        elif len(qubits) != 1:
            raise ValueError('circuit: %s needs one qubit: %r' % (name, stmt[:80]))
        gates.append((name, tuple(qubits)))
    if n == 0:
        raise ValueError('circuit: no qubit register')
    return Circuit(n, gates)
