"""Common channel embedding, coherent displacement and composite models."""

from functools import cached_property

from . import qnet as q
from ._model import _Model, _simplify
from .node import Node, NodeModel, _port_names
from .spaces import TensorSpace


def _snapshot(node: Node | NodeModel) -> NodeModel:
    if isinstance(node, Node):
        return node.compile()
    if isinstance(node, NodeModel):
        return node
    raise TypeError("Expected a Node or compiled NodeModel")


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


def _finish_slh(bare, nodes, links, amplitudes):
    """Separate propagation and coherent input from the local Hamiltonians."""
    local_h = sum((node.slh.H for node in nodes), q.ZeroOperator)
    h_cascade = _simplify(bare.H - local_h, links)
    if all(beta == 0 for beta in amplitudes):
        return bare, h_cascade, q.ZeroOperator
    displaced = bare.coherent_input(*amplitudes)
    h_input = _simplify(displaced.H - bare.H, links)
    return q.SLH(displaced.S, displaced.L, bare.H + h_input), h_cascade, h_input


class _CompositeModel(_Model):
    """Observables shared by compiled chains and directed networks."""

    nodes: tuple[NodeModel, ...]
    slh: q.SLH
    output_ports: tuple[str, ...]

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

    def _check_ports(self, links, *vectors):
        names = [node.basis.id for node in self.nodes]
        if len(set(names)) != len(names) or any(node.time != self.time for node in self.nodes):
            raise ValueError("Expected distinct nodes with a common time")
        for ports in (self.input_ports, self.output_ports):
            _port_names(ports)
        if any(len(v) != self.slh.cdim for v in (self.input_ports, self.output_ports, *vectors)):
            raise ValueError("Expected one name and field reference per SLH port")
        if len(self.link_loss_ports) != len(links):
            raise ValueError("Expected one loss port entry per link")
        for link, port in zip(links, self.link_loss_ports):
            if (link.efficiency is None) != (port is None) or (
                    port is not None and port not in self.output_ports):
                raise ValueError("Loss port inconsistent with link")

    def loss_port(self, segment: int) -> str | None:
        """One-based link number in chain or graph connection order."""
        if type(segment) is not int or not 1 <= segment <= len(self.link_loss_ports):
            raise ValueError("Select an existing link by its one-based number")
        return self.link_loss_ports[segment-1]
