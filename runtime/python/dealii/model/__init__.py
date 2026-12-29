"""UFL domains, spaces and numerical coefficients backed by deal.II handles."""

from .objects import Constant, Function, FunctionSpace, Mesh, UnitSquareMesh, VectorFunctionSpace

__all__ = ["Constant", "Function", "FunctionSpace", "Mesh", "UnitSquareMesh", "VectorFunctionSpace"]
