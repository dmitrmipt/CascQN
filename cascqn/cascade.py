"""Directed chains of finite SLH nodes with instantaneous links."""

from collections.abc import Iterable, Sequence, Set
from dataclasses import dataclass
from functools import cached_property

import sympy as sp

from . import qnet as q
from ._dependencies import slh_dependencies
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


@dataclass(frozen=True)
class Link:
    """Phase shift and optional power transmission of one segment of a chain."""

    phase: sp.Expr = sp.S.Zero
    efficiency: sp.Expr | None = None

    def __post_init__(self):
        object.__setattr__(self, "phase", _real(self.phase, "Phase"))
        if self.efficiency is not None:
            eta = _scalar(self.efficiency)
            _check_efficiency(eta)
            object.__setattr__(self, "efficiency", eta)

    @property
    def transmission(self):
        """Complex amplitude from the incident to the transmitted port."""
        z = sp.exp(sp.I * self.phase)
        return z if self.efficiency is None else z * sp.sqrt(self.efficiency)

    @property
    def slh(self):
        if self.efficiency is None:
            return q.PhaseCC(phase=self.phase).toSLH()
        # Beam splitter followed by a phase shifter on the transmitted arm.
        a, b = sp.sqrt(self.efficiency), sp.sqrt(1 - self.efficiency)
        z = sp.exp(sp.I * self.phase)
        return q.SLH([[self.transmission, -z * b], [b, a]], [[0], [0]], 0)


def _simplify(expr, links):
    # Nonnegative eta alone does not tell SymPy that 1-eta is nonnegative.
    rules = {}
    for link in links:
        if link.efficiency is not None:
            r = sp.sqrt(1 - link.efficiency)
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


def _finish_slh(bare, nodes, links, amplitudes):
    """Separate propagation and coherent input from the local Hamiltonians."""
    local_h = sum((node.slh.H for node in nodes), q.ZeroOperator)
    h_cascade = _simplify(bare.H - local_h, links)
    if all(beta == 0 for beta in amplitudes):
        return bare, h_cascade, q.ZeroOperator
    displaced = bare.coherent_input(*amplitudes)
    h_input = _simplify(displaced.H - bare.H, links)
    return q.SLH(displaced.S, displaced.L, bare.H + h_input), h_cascade, h_input


class _CompositeModel:
    """Observables shared by compiled chains and directed networks."""

    nodes: tuple[NodeModel, ...]
    slh: q.SLH
    output_ports: tuple[str, ...]

    @property
    def required_parameters(self):
        """Scalar symbols and applied time functions needed for this model."""
        return slh_dependencies(self)

    @cached_property
    def space(self) -> TensorSpace:
        """Keep all physical factors in registration order, even at zero coupling."""
        return TensorSpace(q.ProductSpace.create(*(node.basis.hs for node in self.nodes)))

    @cached_property
    def H0(self):
        return sum((node.H0 for node in self.nodes), q.ZeroOperator)

    @cached_property
    def H_drive(self):
        return sum((node.H_drive for node in self.nodes), q.ZeroOperator)

    def coupling(self, output: str) -> q.Operator:
        """Output operator, including the coherent displacement, if present."""
        if output not in self.output_ports:
            raise KeyError(f"Unknown output {output!r}, available {self.output_ports}")
        return self.slh.L[self.output_ports.index(output), 0]

    def drift(self, observable: q.Operator) -> q.Operator:
        """Adjoint generator on an observable with no explicit time derivative."""
        rhs = self.slh.symbolic_heisenberg_eom(observable, expand_simplify=False)
        return self.simplify(rhs)

    def flux(self, output: str) -> q.Operator:
        """Normally ordered output intensity operator for vacuum fluctuations."""
        jump = self.coupling(output)
        return self.simplify(jump.dag() * jump)


@dataclass(frozen=True)
class CascadeModel(_CompositeModel):
    """Compiled linear cascade, ordered from the first to the last emitter."""

    nodes: tuple[NodeModel, ...]
    line_ports: tuple[str, ...]
    links: tuple[Link, ...]
    link_loss_ports: tuple[str | None, ...]
    input_amplitude: sp.Expr
    input_ports: tuple[str, ...]
    output_ports: tuple[str, ...]
    field_frequencies: tuple[sp.Expr, ...]
    slh: q.SLH
    H_cascade: q.Operator
    H_input: q.Operator

    @property
    def efficiencies(self):
        return tuple(link.efficiency for link in self.links if link.efficiency is not None)

    @property
    def upstream(self):
        return self.nodes[0]

    @property
    def downstream(self):
        return self.nodes[-1]

    @property
    def time(self):
        return self.upstream.time

    @property
    def phase(self):
        """Single-link shorthand retained for two-node cascades."""
        if len(self.links) != 1:
            raise AttributeError("Use model.links[i].phase for individual segments")
        return self.links[0].phase

    @property
    def efficiency(self):
        """Single-link shorthand retained for two-node cascades."""
        if len(self.links) != 1:
            raise AttributeError("Use model.links[i].efficiency for individual segments")
        return self.links[0].efficiency

    @property
    def scattering_verified(self):
        return all(node.scattering_verified for node in self.nodes)

    def simplify(self, expr):
        """Simplify on the physical domain 0 <= efficiency <= 1 of each link."""
        return _simplify(expr, self.links)

    def prefix(self, count: int) -> "CascadeModel":
        """Rebuild the first count nodes with the same incident field and links."""
        if type(count) is not int or not 1 <= count <= len(self.nodes):
            raise ValueError(f"Prefix length must be between 1 and {len(self.nodes)}")
        if count == len(self.nodes):
            return self
        return chain(self.nodes[:count], ports=self.line_ports[:count],
                     links=self.links[:count - 1], input_amplitude=self.input_amplitude)


def chain(nodes: Iterable[Node | NodeModel], *, links: Iterable[Link] | None = None,
          ports: Sequence[str] | None = None, input_amplitude=0) -> CascadeModel:
    """Connect N nodes in propagation order along one selected port per node.

    The default ports are all named 'line'. Provide exactly N-1 links or
    omit links for ideal propagation. Each explicit efficiency, including
    unity, reserves its own vacuum input and loss output. Other local ports
    remain external. A coherent input is applied once at the entrance.
    """
    if any(isinstance(items, Set) for items in (nodes, ports, links)):
        raise TypeError("Nodes, ports and links must be ordered")
    models = tuple(_snapshot(node) for node in nodes)
    n = len(models)
    if not models:
        raise ValueError("A chain needs at least one node")
    if len({node.basis.id for node in models}) != n:
        raise ValueError("A cascade requires distinct node identifiers")
    if any(node.time != models[0].time for node in models):
        raise ValueError("All nodes must use the same time symbol")
    if isinstance(ports, str):
        raise TypeError("Provide a sequence with one port name per node")
    names = ("line",) * n if ports is None else tuple(ports)
    if len(names) != n:
        raise ValueError(f"Expected {n} port names, one per node")
    segments = (Link(),) * (n - 1) if links is None else tuple(links)
    if len(segments) != n - 1:
        raise ValueError(f"Expected {n - 1} links for {n} nodes")
    if not all(isinstance(link, Link) for link in segments):
        raise TypeError("Each segment must be a Link")
    beta = _scalar(input_amplitude)
    selected = [_port_index(node, name) for node, name in zip(models, names)]
    reference = models[0].field_frequencies[selected[0]]
    for node, i in zip(models[1:], selected[1:]):
        if sp.simplify(reference - node.field_frequencies[i]) != 0:
            raise ValueError(
                f"Different field reference frequencies at {node.basis.id}.{node.ports[i]}"
            )

    # Reserve the through channel first, then one independent arm per lossy
    # link. Number arms by physical segment, even if earlier links are ideal.
    inputs = [f"{models[0].basis.id}.{names[0]}"]
    outputs = [f"{models[-1].basis.id}.{names[-1]}"]
    refs = [reference]
    link_slots, losses = [], []
    for k, link in enumerate(segments, 1):
        slots = [0]
        loss = None
        if link.efficiency is not None:
            slots.append(len(inputs))
            suffix = "" if n == 2 else f"_{k}"
            loss = "link_loss" + suffix
            inputs.append("vacuum" + suffix)
            outputs.append(loss)
            refs.append(reference)
        link_slots.append(slots)
        losses.append(loss)

    node_slots = []
    for node, i in zip(models, selected):
        slots = []
        for j, name in enumerate(node.ports):
            if j == i:
                slots.append(0)
            else:
                slots.append(len(inputs))
                label = f"{node.basis.id}.{name}"
                inputs.append(label)
                outputs.append(label)
                refs.append(node.field_frequencies[j])
        node_slots.append(slots)

    size = len(inputs)
    if len(set(inputs)) != size or len(set(outputs)) != size:
        raise ValueError("Ambiguous external port names")
    bare = _embed(models[0].slh, node_slots[0], size)
    for k, link in enumerate(segments):
        line = _embed(link.slh, link_slots[k], size)
        following = _embed(models[k + 1].slh, node_slots[k + 1], size)
        # Feed the whole preceding field through the next link. The series
        # product couples the next node to every emitter reaching it.
        bare = following.series_with_slh(line.series_with_slh(bare))

    amplitudes = [beta] + [sp.S.Zero] * (size - 1)
    network, h_cascade, h_input = _finish_slh(bare, models, segments, amplitudes)

    return CascadeModel(
        models, names, segments, tuple(losses), beta, tuple(inputs), tuple(outputs),
        tuple(refs), network, h_cascade, h_input,
    )


def cascade(upstream: Node | NodeModel, downstream: Node | NodeModel, *,
            out_port: str = "line", in_port: str = "line", phase=0,
            efficiency=None, input_amplitude=0) -> CascadeModel:
    """Feed one upstream output into one downstream input.

    Set efficiency to a power fraction to insert a beam splitter and a
    vacuum input. Omit it for an ideal line without the auxiliary port.
    input_amplitude is the coherent amplitude incident on the first port
    of the resulting network, in inverse square root seconds.
    """
    return chain((upstream, downstream), ports=(out_port, in_port),
                 links=(Link(phase, efficiency),), input_amplitude=input_amplitude)
