"""Compile instantaneous, acyclic networks of named SLH components."""

from collections.abc import Mapping
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter

import sympy as sp

from . import qnet as q
from ._assembly import _CompositeModel, _embed, _finish_slh, _snapshot
from ._model import _simplify
from .cascade import Link
from .node import Node, NodeModel, _frequency, _port_names, _real, _scattering
from .parameters import _scalar


@dataclass(frozen=True)
class Connection:
    """An output wired to an input, optionally through a lossy phase shifter."""

    source: str
    target: str
    link: Link


@dataclass(frozen=True)
class _Passive:
    ports: tuple[str, ...]
    field_frequencies: tuple[sp.Expr, ...]
    slh: q.SLH
    scattering_verified: bool
    splitter: Link | None = None


@dataclass(frozen=True)
class SymbolicModel(_CompositeModel):
    """Network snapshot. Columns of S follow inputs, rows of S and L follow outputs."""

    nodes: tuple[NodeModel, ...]
    components: tuple[tuple[str, NodeModel | _Passive], ...]
    connections: tuple[Connection, ...]
    link_loss_ports: tuple[str | None, ...]
    input_ports: tuple[str, ...]
    output_ports: tuple[str, ...]
    input_frequencies: tuple[sp.Expr, ...]
    output_frequencies: tuple[sp.Expr, ...]
    input_amplitudes: tuple[sp.Expr, ...]
    time: sp.Symbol
    slh: q.SLH
    H_cascade: q.Operator
    H_input: q.Operator

    def __post_init__(self):
        if self.nodes != tuple(c for _, c in self.components if isinstance(c, NodeModel)):
            raise ValueError("Nodes do not match network components")
        self._check_ports(tuple(edge.link for edge in self.connections),
                          self.input_frequencies, self.output_frequencies, self.input_amplitudes)

    @property
    def scattering_verified(self):
        return all(component.scattering_verified for _, component in self.components)

    @property
    def parameters(self):
        """Free symbols in the compiled triple, apart from the time variable."""
        return frozenset(self.slh.free_symbols) - {self.time}

    @property
    def discarded(self):
        """Local harmonics dropped before assembly, with their site IDs."""
        return tuple((node.basis.id, term) for node in self.nodes for term in node.discarded)

    @property
    def _optics(self):
        return _optics(self.components, self.connections)

    @property
    def efficiencies(self):
        """Power fractions assumed to lie in [0, 1], including passive splitters."""
        return tuple(link.efficiency for link in self._optics if link.efficiency is not None)

    def simplify(self, expr):
        return _simplify(expr, self._optics)


def _optics(components, connections):
    segments = tuple(edge.link for edge in connections)
    return segments + tuple(c.splitter for _, c in components
                            if isinstance(c, _Passive) and c.splitter is not None)


def _owner(endpoint):
    return endpoint.partition(".")[0]


def _order(components, connections):
    graph = TopologicalSorter()
    for name in components:
        graph.add(name)
    for edge in connections:
        graph.add(_owner(edge.target), _owner(edge.source))
    try:
        return tuple(graph.static_order())
    except CycleError as exc:
        raise ValueError("Directed cycle: " + " -> ".join(exc.args[1])) from None


def _reorder_outputs(slh, rows):
    """Permute only outgoing fields. Incoming fields have their own order."""
    if rows == list(range(len(rows))):
        return slh
    return q.SLH([[slh.S[i, j] for j in range(len(rows))] for i in rows],
                 [[slh.L[i, 0]] for i in rows], slh.H)


class QuantumNetwork:
    """Mutable wiring diagram. Adding a node captures its current local model.

    Declare components before connecting their 'component.port' endpoints.
    Each port can receive one field and send one field independently.
    """

    def __init__(self, *nodes: Node | NodeModel):
        self._components = {}
        self._frequencies = {}
        self._outgoing = {}
        self._incoming = set()
        for node in nodes:
            self.add(node)

    def _register(self, name, component):
        if not isinstance(name, str) or not name or name.strip() != name or "." in name:
            raise ValueError("Expected a non-empty component name without dots")
        if name in self._components:
            raise ValueError(f"Duplicate component {name!r}")
        self._components[name] = component
        for port, frequency in zip(component.ports, component.field_frequencies):
            self._frequencies[f"{name}.{port}"] = frequency
        return self

    def add(self, node: Node | NodeModel):
        model = _snapshot(node)
        return self._register(model.basis.id, model)

    def add_scatterer(self, name, ports, scattering, *, frequency=0):
        """Insert a passive multiport with a scalar unitary scattering matrix."""
        ports = _port_names(ports)
        if not ports:
            raise ValueError("A scatterer needs at least one port")
        matrix, verified = _scattering(q.TrivialSpace, ports, scattering)
        slh = q.SLH(matrix, sp.zeros(len(ports), 1), 0)
        refs = (_real(frequency, "Frequency"),) * len(ports)
        return self._register(name, _Passive(ports, refs, slh, verified))

    def add_splitter(self, name, *, efficiency=sp.S.Half, phase=0,
                     ports=("a", "b"), frequency=0):
        """Two accessible arms, with the same phase/sign convention as Link."""
        ports = _port_names(ports)
        if len(ports) != 2 or efficiency is None:
            raise ValueError("A splitter needs two ports and a power transmission")
        splitter = Link(phase, efficiency)
        refs = (_real(frequency, "Frequency"),) * 2
        return self._register(name, _Passive(ports, refs, splitter.slh, True, splitter))

    def connect(self, source: str, target: str, *, link: Link = Link()):
        """Connect a free output to a free input. Cycles are checked at compile time."""
        if not isinstance(link, Link):
            raise TypeError("Expected a Link")
        for endpoint in (source, target):
            if endpoint not in self._frequencies:
                raise KeyError(f"Unknown port {endpoint!r}, available {tuple(self._frequencies)}")
        if source in self._outgoing:
            raise ValueError(f"Output {source!r} already connected, insert a splitter")
        if target in self._incoming:
            raise ValueError(f"Input {target!r} already connected, insert a mixer")
        if sp.simplify(self._frequencies[source] - self._frequencies[target]) != 0:
            raise ValueError(f"Different field reference frequencies at {source} and {target}")
        self._outgoing[source] = Connection(source, target, link)
        self._incoming.add(target)
        return self

    def compile(self, *, inputs: Mapping[str, object] | None = None) -> SymbolicModel:
        """Compile the DAG and displace any named free component inputs once.

        External ports follow component declaration and local port order.
        Each explicit link efficiency adds an independent vacuum/loss pair.
        """
        if not self._components:
            raise ValueError("A network needs at least one component")
        components = tuple(self._components.items())
        nodes = tuple(c for _, c in components if isinstance(c, NodeModel))
        time = nodes[0].time if nodes else sp.Symbol("t", real=True)
        if any(node.time != time for node in nodes):
            raise ValueError("All nodes must use the same time symbol")
        for _, c in components:
            if isinstance(c, _Passive):
                _frequency(c.field_frequencies[0], time)

        refs = self._frequencies.copy()
        edges = tuple(self._outgoing[p] for p in refs if p in self._outgoing)
        order = _order(self._components, edges)
        incoming = [p for p in refs if p not in self._incoming]
        outgoing = [p for p in refs if p not in self._outgoing]
        if inputs is None:
            inputs = {}
        if not isinstance(inputs, Mapping):
            raise TypeError("Provide a mapping of external inputs to amplitudes")
        for name in inputs:
            if name not in incoming:
                raise KeyError(f"{name!r} is not a free input, available {tuple(incoming)}")

        losses, loss_slots = [], {}
        slots = {name: i for i, name in enumerate(incoming)}
        for k, edge in enumerate(edges, 1):
            loss = None
            if edge.link.efficiency is not None:
                vacuum, loss = f"vacuum_{k}", f"link_loss_{k}"
                slots[loss] = loss_slots[edge.source] = len(incoming)
                incoming.append(vacuum)
                outgoing.append(loss)
                refs[vacuum] = refs[loss] = refs[edge.source]
            losses.append(loss)

        amplitudes = tuple(_scalar(inputs.get(p, 0)) for p in incoming)
        size = len(incoming)
        # A slot carries one travelling field. A connection hands the whole
        # field to the next input, including radiation from all earlier nodes.
        bare = None
        for name in order:
            component = self._components[name]
            ports = [f"{name}.{p}" for p in component.ports]
            local = _embed(component.slh, [slots[p] for p in ports], size)
            bare = local if bare is None else local.series_with_slh(bare)
            for port in ports:
                edge = self._outgoing.get(port)
                if edge is None:
                    continue
                slots[edge.target] = slots[port]
                arms = [slots[port]]
                if port in loss_slots:
                    arms.append(loss_slots[port])
                if len(arms) == 2 or edge.link.phase != 0:
                    bare = _embed(edge.link.slh, arms, size).series_with_slh(bare)

        # Loss outputs stay on their vacuum slots. Reorder ordinary outputs
        # independently of insertion order of edges and topological traversal.
        rows = [slots[p] for p in outgoing]
        bare = _reorder_outputs(bare, rows)
        slh, h_cascade, h_input = _finish_slh(bare, nodes, _optics(components, edges), amplitudes)
        return SymbolicModel(
            nodes, components, edges, tuple(losses), tuple(incoming), tuple(outgoing),
            tuple(refs[p] for p in incoming), tuple(refs[p] for p in outgoing),
            amplitudes, time, slh, h_cascade, h_input,
        )
