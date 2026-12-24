"""Figure and table definitions. Importing this package registers all of them (spec.REGISTRY), in
dashboard order: validation, feasibility, centralisation, lengths, sensitivity, appendix tables."""
from . import validation, feasibility, centralisation, lengths, sensitivity, tables  # noqa: F401
