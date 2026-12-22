"""A single directed, instantaneous connection between two named SLH ports."""

from dataclasses import dataclass
from functools import cached_property

import sympy as sp

from . import qnet as q
from .node import Node, NodeModel, _real
from .parameters import _check_efficiency, _scalar
from .spaces import TensorSpace


def _snapshot(node: Node | NodeModel) -> NodeModel:
    if isinstance(node, Node):
        return node.compile()
    if isinstance(node, NodeModel):
        return node
    raise TypeError("Expected a Node or compiled NodeModel")


def _port_index(model: NodeModel, name: str) -> int:
    if name not in model.ports:
        raise KeyError(f"{model.basis.id}: unknown port {name!r}, available {model.ports}")
    return model.ports.index(name)


def _embed(component: q.SLH, slots: list[int], size: int) -> q.SLH:
    """Route a component's ports into a common channel order.

    Unused slots pass straight through. Apply the same permutation to both
    axes of S and to L, even when a selected port is not the first one.
    """
    if slots == list(range(size)):
        return component
    s = [[q.IdentityOperator if i == j else q.ZeroOperator for j in range(size)]
         for i in range(size)]
    l = [[q.ZeroOperator] for _ in range(size)]
    for i, row in enumerate(slots):
        l[row][0] = component.L[i, 0]
        for j, col in enumerate(slots):
            s[row][col] = component.S[i, j]
    return q.SLH(s, l, component.H)


def _link(phase, efficiency):
    if efficiency is None:
        return q.PhaseCC(phase=phase).toSLH()
    # Beam splitter followed by a phase shifter on the transmitted arm.
    a, b = sp.sqrt(efficiency), sp.sqrt(1 - efficiency)
    z = sp.exp(sp.I * phase)
    return q.SLH([[z * a, -z * b], [b, a]], [[0], [0]], 0)


def _simplify(expr, efficiency):
    # Nonnegative eta alone does not tell SymPy that 1-eta is nonnegative.
    # Use this extra assumption only inside the physical link's domain.
    rules = {}
    if efficiency is not None:
        r = sp.sqrt(1 - efficiency)
        if r.is_real is not True:
            rules[sp.conjugate(r)] = r

    def scalar(x):
        # QNET supplies either a SymPy expression or a ScalarValue wrapper.
        return sp.simplify(sp.sympify(x).xreplace(rules))

    if isinstance(expr, sp.MatrixBase):
        return expr.applyfunc(scalar)
    if isinstance(expr, sp.Basic):
        return scalar(expr)
    return expr.expand().simplify_scalar(func=scalar)


@dataclass(frozen=True)
class CascadeModel:
    """A two-node network and its external channel map.

    The first input is incident on the upstream node. The first output
    leaves the downstream node. The optional loss arm occupies slot 1.
    """

    upstream: NodeModel
    downstream: NodeModel
    phase: sp.Expr
    efficiency: sp.Expr | None
    input_amplitude: sp.Expr
    input_ports: tuple[str, ...]
    output_ports: tuple[str, ...]
    field_frequencies: tuple[sp.Expr, ...]
    slh: q.SLH
    H_cascade: q.Operator
    H_input: q.Operator

    @cached_property
    def space(self) -> TensorSpace:
        """Keep both local factors even when a coupling is set to zero."""
        return TensorSpace(self.upstream.basis.hs * self.downstream.basis.hs)

    @property
    def H0(self):
        return self.upstream.H0 + self.downstream.H0

    @property
    def H_drive(self):
        return self.upstream.H_drive + self.downstream.H_drive

    @property
    def scattering_verified(self):
        return self.upstream.scattering_verified and self.downstream.scattering_verified

    def coupling(self, output: str) -> q.Operator:
        """Output operator, including the coherent displacement, if present."""
        if output not in self.output_ports:
            raise KeyError(f"Unknown output {output!r}, available {self.output_ports}")
        return self.slh.L[self.output_ports.index(output), 0]

    def simplify(self, expr):
        """Simplify on the physical domain 0 <= efficiency <= 1."""
        return _simplify(expr, self.efficiency)

    def drift(self, observable: q.Operator) -> q.Operator:
        """Adjoint generator on an observable with no explicit time derivative."""
        rhs = self.slh.symbolic_heisenberg_eom(observable, expand_simplify=False)
        return self.simplify(rhs)

    def flux(self, output: str) -> q.Operator:
        """Normally ordered output intensity operator for vacuum fluctuations."""
        jump = self.coupling(output)
        return self.simplify(jump.dag() * jump)


def cascade(upstream: Node | NodeModel, downstream: Node | NodeModel, *,
            out_port: str = "line", in_port: str = "line", phase=0,
            efficiency=None, input_amplitude=0) -> CascadeModel:
    """Feed one upstream output into one downstream input.

    Set efficiency to a power fraction to insert a beam splitter and a
    vacuum input. Omit it for an ideal line without the auxiliary port.
    input_amplitude is the coherent amplitude incident on the first port
    of the resulting network, in inverse square root seconds.
    """
    a, b = _snapshot(upstream), _snapshot(downstream)
    if a.basis.id == b.basis.id:
        raise ValueError("A cascade requires distinct node identifiers")
    if a.time != b.time:
        raise ValueError("Both nodes must use the same time symbol")
    i, j = _port_index(a, out_port), _port_index(b, in_port)
    reference = a.field_frequencies[i]
    if sp.simplify(reference - b.field_frequencies[j]) != 0:
        raise ValueError("The connected ports have different field reference frequencies")
    phase = _real(phase, "Phase")
    beta = _scalar(input_amplitude)
    if efficiency is not None:
        efficiency = _scalar(efficiency)
        _check_efficiency(efficiency)

    inputs = [f"{a.basis.id}.{out_port}"]
    outputs = [f"{b.basis.id}.{in_port}"]
    refs = [reference]
    if efficiency is not None:
        inputs.append("vacuum")
        outputs.append("link_loss")
        refs.append(reference)
    link_slots = list(range(len(inputs)))

    def route(model, selected):
        slots = []
        for k, name in enumerate(model.ports):
            if k == selected:
                slots.append(0)
            else:
                slots.append(len(inputs))
                label = f"{model.basis.id}.{name}"
                inputs.append(label)
                outputs.append(label)
                refs.append(model.field_frequencies[k])
        return slots

    a_slots, b_slots = route(a, i), route(b, j)
    size = len(inputs)
    first = _embed(a.slh, a_slots, size)
    line = _embed(_link(phase, efficiency), link_slots, size)
    second = _embed(b.slh, b_slots, size)

    # Only channel 0 traverses both nodes. The series rule supplies the
    # cross Hamiltonian, including any nontrivial downstream scattering.
    bare = second.series_with_slh(line.series_with_slh(first))
    h_cascade = _simplify(bare.H - a.slh.H - b.slh.H, efficiency)
    network = bare
    h_input = q.ZeroOperator
    if beta != 0:
        displaced = bare.coherent_input(beta, *([0] * (size - 1)))
        h_input = _simplify(displaced.H - bare.H, efficiency)
        network = q.SLH(displaced.S, displaced.L, bare.H + h_input)

    return CascadeModel(
        a, b, phase, efficiency, beta, tuple(inputs), tuple(outputs), tuple(refs),
        network, h_cascade, h_input,
    )
