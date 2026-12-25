"""Symbolic master equations with explicit edits and an independent output map."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

from . import qnet as q
from ._dependencies import dependencies
from .cascade import CascadeModel
from .network import SymbolicModel
from .node import Node, NodeModel, _port_names
from .spaces import TensorSpace


@dataclass(frozen=True)
class MasterEquation:
    """A generator acting on density matrices, with its source and edit history."""

    model: NodeModel | CascadeModel | SymbolicModel
    generator: q.SuperOperator
    outputs: Mapping[str, q.Operator]
    history: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.generator, q.SuperOperator):
            raise TypeError("Expected a QNET superoperator")
        if not self.generator.space.is_tensor_factor_of(self.space.full_space):
            raise ValueError("Generator acts outside the model space")
        _port_names(tuple(self.outputs))
        for op in self.outputs.values():
            if not isinstance(op, q.Operator) or not op.space.is_tensor_factor_of(self.space.full_space):
                raise ValueError("Expected output operators on the model space")
        object.__setattr__(self, "outputs", MappingProxyType(dict(self.outputs)))

    @property
    def space(self):
        if isinstance(self.model, NodeModel):
            return TensorSpace(self.model.basis.hs)
        return self.model.space

    @property
    def time(self):
        return self.model.time

    @property
    def required_parameters(self):
        """Current generator and detector fields, excluding retired terms."""
        return dependencies(self.time, self.generator, *self.outputs.values())

    def rhs(self, rho):
        """Apply the current symbolic generator to an operator."""
        if not isinstance(rho, q.Operator) or not rho.space.is_tensor_factor_of(self.space.full_space):
            raise ValueError("Expected an operator on the model space")
        return (self.generator * rho).expand().simplify_scalar()

    def with_generator(self, generator, *, label, outputs=None):
        """Replace the entire generator. By default keep the original detectors."""
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Describe the generator change in label")
        return replace(self, generator=generator, history=(*self.history, label),
                       outputs=self.outputs if outputs is None else outputs)

    def add_term(self, term, *, label, outputs=None):
        """Include an additional physical process or a correction term."""
        if not isinstance(term, q.SuperOperator):
            raise TypeError("Expected a QNET superoperator")
        return self.with_generator(self.generator + term, label=label, outputs=outputs)


def master_equation(model):
    """Freeze the symbolic Liouvillian before applying analytical transformations."""
    if isinstance(model, Node):
        model = model.compile()
    if not isinstance(model, (NodeModel, CascadeModel, SymbolicModel)):
        raise TypeError("Expected a node, chain or network model")
    ports = model.ports if isinstance(model, NodeModel) else model.output_ports
    return MasterEquation(model, model.slh.symbolic_liouvillian(),
                          {name: model.coupling(name) for name in ports})
