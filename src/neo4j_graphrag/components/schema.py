#  Copyright (c) "Neo4j"
#  Neo4j Sweden AB [https://neo4j.com]
#  #
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#  #
#      https://www.apache.org/licenses/LICENSE-2.0
#  #
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
from __future__ import annotations

import enum
import json
import logging
import re
import warnings
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
    TypeAlias,
    Union,
    cast,
)

import neo4j
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationError,
    field_validator,
    model_validator,
    validate_call,
)
from typing_extensions import Self

from neo4j_graphrag.exceptions import (
    LLMGenerationError,
    SchemaExtractionError,
    SchemaValidationError,
)
from neo4j_graphrag.components.base import Component, DataModel
from neo4j_graphrag.components.types import TextChunk
from neo4j_graphrag.experimental.pipeline.types.schema import (
    EntityInputType,
    RelationInputType,
)
from neo4j_graphrag.generation import PromptTemplate, SchemaExtractionTemplate
from neo4j_graphrag.llm import LLMInterface
from neo4j_graphrag.schema import get_structured_schema
from neo4j_graphrag.types import LLMMessage
from neo4j_graphrag.utils.file_handler import FileFormat, FileHandler
from neo4j_graphrag.utils.json_schema_structured_output import (
    make_strict_json_schema_for_structured_output,
)

if TYPE_CHECKING:
    from neo4j_graphrag.components.graph_schema_extraction import (
        GraphSchemaExtractionOutput,
    )

logger = logging.getLogger(__name__)

DEFAULT_SCHEMA_MAX_INPUT_CHARS = 100_000

# Shared with :class:`ExtractedPropertyType` (schema extraction structured output).
Neo4jPropertyTypeName: TypeAlias = Literal[
    "BOOLEAN",
    "DATE",
    "DURATION",
    "FLOAT",
    "INTEGER",
    "LIST",
    "LOCAL_DATETIME",
    "LOCAL_TIME",
    "POINT",
    "STRING",
    "ZONED_DATETIME",
    "ZONED_TIME",
]

_DUNDER_RE = re.compile(r"^__|__$")


class GraphConstraintType(str, enum.Enum):
    """Constraint kinds for :class:`ConstraintType`.

    ``UNIQUENESS`` supports both node and relationship scope; composite (multi-property)
    constraints are allowed.  ``EXISTENCE`` marks a mandatory (non-null) node or
    relationship property (single property only — Neo4j does not support composite
    existence).  ``KEY`` matches Neo4j NODE KEY / RELATIONSHIP KEY: mandatory and unique;
    supports composite (multi-property) constraints. KEY subsumes EXISTENCE for its
    properties — do not combine KEY and EXISTENCE on the same property.
    """

    UNIQUENESS = "UNIQUENESS"
    EXISTENCE = "EXISTENCE"
    KEY = "KEY"


def _reject_dunder_label(label: str, kind: str) -> str:
    """Raise ValueError if *label* starts or ends with double underscores."""
    if _DUNDER_RE.search(label):
        raise ValueError(
            f"{kind} label '{label}' uses a reserved '__' prefix or suffix. "
            "This convention is reserved for internal Neo4j GraphRAG labels."
        )
    return label


class PropertyType(BaseModel):
    """
    Represents a property on a node or relationship in the graph.
    """

    name: str
    # See https://neo4j.com/docs/cypher-manual/current/values-and-types/property-structural-constructed/#property-types
    type: Neo4jPropertyTypeName
    description: str = ""
    required: bool = Field(
        default=False,
        deprecated=(
            "Use GraphSchema.constraints with type EXISTENCE instead of PropertyType.required. "
            "Uniqueness does not imply existence; model existence explicitly with EXISTENCE constraints."
        ),
    )
    model_config = ConfigDict(
        frozen=True,
    )


def default_additional_item(key: str) -> Callable[[dict[str, Any]], bool]:
    def wrapper(validated_data: dict[str, Any]) -> bool:
        return len(validated_data.get(key, [])) == 0

    return wrapper


class NodeType(BaseModel):
    """
    Represents a possible node in the graph.
    """

    label: str
    description: str = ""
    properties: list[PropertyType] = Field(default_factory=list, min_length=1)
    additional_properties: bool = Field(
        default_factory=default_additional_item("properties")
    )

    @field_validator("label")
    @classmethod
    def label_must_not_use_dunder(cls, v: str) -> str:
        return _reject_dunder_label(v, "Node")

    @model_validator(mode="before")
    @classmethod
    def validate_input_if_string(cls, data: EntityInputType) -> EntityInputType:
        if isinstance(data, str):
            logger.info(
                f"Converting string '{data}' to NodeType with default 'name' property "
                f"and additional_properties=True to allow flexible property extraction."
            )
            return {
                "label": data,
                # added to satisfy the model validation (min_length=1 for properties of node types)
                "properties": [{"name": "name", "type": "STRING"}],
                # allow LLM to extract additional properties beyond the default "name"
                "additional_properties": True,  # type: ignore[dict-item]
            }
        if isinstance(data, dict) and "properties" not in data:
            if data.get("additional_properties") is False:  # type: ignore[comparison-overlap]
                return data
            label = data.get("label", "")
            logger.info(
                f"No properties defined for NodeType '{label}'. "
                f"Adding default 'name' property and additional_properties=True "
                f"to allow flexible property extraction."
            )
            return {
                **data,
                # added to satisfy the model validation (min_length=1 for properties of node types)
                "properties": [{"name": "name", "type": "STRING"}],
                # allow LLM to extract additional properties beyond the default "name"
                "additional_properties": True,  # type: ignore[dict-item]
            }

        return data

    @model_validator(mode="after")
    def validate_additional_properties(self) -> Self:
        if len(self.properties) == 0 and not self.additional_properties:
            raise ValueError(
                "Using `additional_properties=False` with no defined "
                "properties will cause the model to be pruned during graph cleaning. "
                f"Define some properties or remove this NodeType: {self}"
            )
        return self

    def property_type_from_name(self, name: str) -> Optional[PropertyType]:
        for prop in self.properties:
            if prop.name == name:
                return prop
        return None


class RelationshipType(BaseModel):
    """
    Represents a possible relationship between nodes in the graph.
    """

    label: str
    description: str = ""
    properties: list[PropertyType] = []
    additional_properties: bool = Field(
        default_factory=default_additional_item("properties")
    )

    @field_validator("label")
    @classmethod
    def label_must_not_use_dunder(cls, v: str) -> str:
        return _reject_dunder_label(v, "Relationship")

    @model_validator(mode="before")
    @classmethod
    def validate_input_if_string(cls, data: RelationInputType) -> RelationInputType:
        if isinstance(data, str):
            return {"label": data}
        return data

    @model_validator(mode="after")
    def validate_additional_properties(self) -> Self:
        if len(self.properties) == 0 and not self.additional_properties:
            logger.info(
                f"Auto-correcting RelationshipType '{self.label}': "
                f"Setting additional_properties=True because properties list is empty. "
                f"This allows the LLM to extract properties during graph construction."
            )
            self.additional_properties = True
        return self

    def property_type_from_name(self, name: str) -> Optional[PropertyType]:
        for prop in self.properties:
            if prop.name == name:
                return prop
        return None


class ConstraintType(BaseModel):
    """
    Represents a schema-level constraint on a node or relationship property.

    All three types (``UNIQUENESS``, ``EXISTENCE``, ``KEY``) use exactly one of
    ``node_type`` or ``relationship_type`` (non-empty), like Neo4j node vs relationship scope.

    ``UNIQUENESS`` and ``KEY`` support composite (multi-property) constraints via
    ``property_names``.  ``EXISTENCE`` requires exactly one property (Neo4j does not
    support composite existence constraints).

    .. deprecated:: 0.x
        ``property_name`` is deprecated in favour of ``property_names``.
        It is kept for backward compatibility and is automatically migrated.
    """

    type: GraphConstraintType
    property_name: str = Field(
        default="",
        deprecated=(
            "Use property_names (a tuple of one or more names) instead of "
            "property_name. property_name is kept for backward compatibility."
        ),
    )
    property_names: Tuple[str, ...] = Field(min_length=1)
    node_type: Optional[str] = None
    relationship_type: Optional[str] = None

    model_config = ConfigDict(
        frozen=True,
        use_enum_values=True,
    )

    @model_validator(mode="before")
    @classmethod
    def migrate_property_name_to_property_names(cls, data: Any) -> Any:
        """Backward-compat migration: ``property_name`` → ``property_names``; normalizes empty-string scope fields to ``None``."""
        if not isinstance(data, dict):
            return data
        for field in ("node_type", "relationship_type"):
            if field in data and (data[field] or "").strip() == "":
                data[field] = None
        pn = data.get("property_name") or ""
        pns = data.get("property_names") or ()
        if isinstance(pns, str):
            pns = (pns,)
        else:
            pns = tuple(pns)
        if pns and not pn:
            data["property_name"] = pns[0]
        elif pn and not pns:
            data["property_names"] = (pn,)
        elif pn and pns:
            # property_names takes precedence; keep property_name in sync
            data["property_name"] = pns[0]
        return data

    @model_validator(mode="after")
    def validate_constraint_shape(self) -> Self:
        if self.type in (
            GraphConstraintType.UNIQUENESS,
            GraphConstraintType.EXISTENCE,
            GraphConstraintType.KEY,
        ):
            has_node = bool(self.node_type and self.node_type.strip())
            has_rel = bool(self.relationship_type and self.relationship_type.strip())
            if has_node == has_rel:
                raise ValueError(
                    f"{self.type} constraint requires exactly one of node_type or "
                    "relationship_type (non-empty), not both and not neither."
                )
        if self.type == GraphConstraintType.EXISTENCE and len(self.property_names) != 1:
            raise ValueError(
                "EXISTENCE constraint must have exactly one property; "
                "Neo4j does not support composite existence constraints."
            )
        return self


def _validate_constraint_property_defined(
    constraint: ConstraintType,
    *,
    node_type_index: dict[str, NodeType],
    relationship_type_index: dict[str, RelationshipType],
    kind: GraphConstraintType,
) -> None:
    """Raise SchemaValidationError if any property in the constraint is not declared on the entity."""
    has_node = bool(constraint.node_type and constraint.node_type.strip())
    has_rel = bool(
        constraint.relationship_type and constraint.relationship_type.strip()
    )
    if has_node:
        if constraint.node_type not in node_type_index:
            raise SchemaValidationError(
                f"Constraint references undefined node type: {constraint.node_type}"
            )
        node_type = node_type_index[constraint.node_type]
        valid_property_names = {p.name for p in node_type.properties}
        for pn in constraint.property_names:
            if pn not in valid_property_names:
                raise SchemaValidationError(
                    f"{kind.value} constraint references undefined property "
                    f"'{pn}' on node type '{constraint.node_type}'. "
                    f"Valid properties: {valid_property_names}"
                )
    elif has_rel:
        rlabel = constraint.relationship_type
        assert rlabel is not None
        if rlabel not in relationship_type_index:
            raise SchemaValidationError(
                f"Constraint references undefined relationship type: {rlabel}"
            )
        rel_type = relationship_type_index[rlabel]
        valid_property_names = {p.name for p in rel_type.properties}
        for pn in constraint.property_names:
            if pn not in valid_property_names:
                raise SchemaValidationError(
                    f"{kind.value} constraint references undefined property "
                    f"'{pn}' on relationship type '{rlabel}'. "
                    f"Valid properties: {valid_property_names}"
                )


def _format_duplicate_type_labels_error(
    duplicates: dict[str, list[NodeType]] | dict[str, list[RelationshipType]],
    *,
    singular: str,
    guidance: str,
) -> str:
    """Build the SchemaValidationError message for duplicate type labels."""
    parts: list[str] = []
    for label, entries in duplicates.items():
        property_sets = ", ".join(
            "{" + ", ".join(sorted(p.name for p in entry.properties)) + "}"
            for entry in entries
            if entry.properties
        )
        message = f"Duplicate {singular} '{label}' defined {len(entries)} times"
        if property_sets:
            message += f" with property sets: {property_sets}"
        parts.append(f"{message}.")
    parts.append(guidance)
    return "\n".join(parts)


def _format_duplicate_relationship_types_error(
    duplicates: dict[str, list[RelationshipType]],
) -> str:
    """Build the SchemaValidationError message for duplicate relationship-type labels."""
    return _format_duplicate_type_labels_error(
        duplicates,
        singular="relationship type",
        guidance=(
            "In Neo4j a relationship type is global per name: entries sharing a label "
            "describe the same type, and any constraint on it applies to every instance "
            "regardless of source/target nodes. Define the relationship type once and reuse it across patterns, "
            "or use distinct relationship types when patterns need different properties "
            "or constraints."
        ),
    )


def _format_duplicate_node_types_error(
    duplicates: dict[str, list[NodeType]],
) -> str:
    """Build the SchemaValidationError message for duplicate node-type labels."""
    return _format_duplicate_type_labels_error(
        duplicates,
        singular="node type",
        guidance=(
            "In Neo4j a node label is global per name: entries sharing a label "
            "describe the same type, and any constraint on it applies to every instance. "
            "Define the node type once, or use distinct labels when types need different "
            "properties or constraints."
        ),
    )


class Pattern(BaseModel):
    """Represents a relationship pattern in the graph schema.

    This model provides backward compatibility with tuple-based patterns
    through helper methods (__iter__, __getitem__, __eq__, __hash__).
    """

    source: str
    relationship: str
    target: str

    model_config = ConfigDict(frozen=True)

    def __iter__(self) -> Iterator[str]:  # type: ignore[override]
        """Allow unpacking: source, rel, target = pattern"""
        return iter((self.source, self.relationship, self.target))

    def __getitem__(self, index: int) -> str:
        """Allow indexing: pattern[0] returns source"""
        return (self.source, self.relationship, self.target)[index]

    def __eq__(self, other: object) -> bool:
        """Allow comparison with tuples for backward compatibility."""
        if isinstance(other, Pattern):
            return (
                self.source,
                self.relationship,
                self.target,
            ) == (
                other.source,
                other.relationship,
                other.target,
            )
        if isinstance(other, (tuple, list)) and len(other) == 3:
            return (self.source, self.relationship, self.target) == tuple(other)
        return False

    def __hash__(self) -> int:
        return hash((self.source, self.relationship, self.target))


class GraphSchema(DataModel):
    """This model represents the expected
    node and relationship types in the graph.

    It is used both for guiding the LLM in the entity and relation
    extraction component, and for cleaning the extracted graph in a
    post-processing step.

    .. warning::

        This model is immutable.
    """

    node_types: Tuple[NodeType, ...]
    relationship_types: Tuple[RelationshipType, ...] = tuple()
    patterns: Tuple[Pattern, ...] = tuple()
    constraints: Tuple[ConstraintType, ...] = tuple()

    additional_node_types: bool = Field(
        default_factory=default_additional_item("node_types")
    )
    additional_relationship_types: bool = Field(
        default_factory=default_additional_item("relationship_types")
    )
    additional_patterns: bool = Field(
        default_factory=default_additional_item("patterns")
    )

    _node_type_index: dict[str, NodeType] = PrivateAttr()
    _relationship_type_index: dict[str, RelationshipType] = PrivateAttr()

    model_config = ConfigDict(
        frozen=True,
    )

    @model_validator(mode="before")
    @classmethod
    def convert_tuple_patterns(cls, data: Any) -> Any:
        """Convert tuple patterns to Pattern objects for backward compatibility."""
        if isinstance(data, dict) and "patterns" in data and data["patterns"]:
            patterns = data["patterns"]
            converted = []
            for p in patterns:
                if isinstance(p, (tuple, list)) and len(p) == 3:
                    converted.append(
                        Pattern(source=p[0], relationship=p[1], target=p[2])
                    )
                else:
                    converted.append(p)
            data["patterns"] = converted
        return data

    @model_validator(mode="before")
    @classmethod
    def migrate_deprecated_required_to_existence_constraints(cls, data: Any) -> Any:
        """Convert legacy ``PropertyType.required`` to ``EXISTENCE`` constraints and clear flags."""
        if not isinstance(data, dict):
            return data

        def _property_type_required_is_true(prop: PropertyType) -> bool:
            # Use model_dump so we do not access the deprecated ``.required`` attribute.
            return prop.model_dump().get("required") is True

        constraints = list(data.get("constraints") or [])

        def _constraint_identity(c: Any) -> tuple[str, str, str, str]:
            if isinstance(c, ConstraintType):
                nt = c.node_type or ""
                rt = c.relationship_type or ""
                pn = c.property_names[0] if c.property_names else c.property_name
                return (str(c.type), nt, rt, pn)
            if isinstance(c, dict):
                pns = c.get("property_names") or ()
                pn = pns[0] if pns else str(c.get("property_name") or "")
                return (
                    str(c.get("type", "")),
                    str(c.get("node_type") or ""),
                    str(c.get("relationship_type") or ""),
                    pn,
                )
            return ("", "", "", "")

        seen_existence: set[tuple[str, str, str]] = set()
        key_covered: set[tuple[str, str, str]] = set()
        for c in constraints:
            t, nt, rt, pn = _constraint_identity(c)
            if t in (GraphConstraintType.EXISTENCE.value, "EXISTENCE"):
                seen_existence.add((nt or "", rt or "", pn))
            if t not in (GraphConstraintType.KEY.value, "KEY"):
                continue
            if isinstance(c, ConstraintType):
                pnames = c.property_names
                nt = c.node_type or ""
                rt = c.relationship_type or ""
            elif isinstance(c, dict):
                pnames = c.get("property_names") or ()
                if isinstance(pnames, str):
                    pnames = (pnames,)
                else:
                    pnames = tuple(pnames)
                if not pnames:
                    pn = c.get("property_name") or ""
                    pnames = (pn,) if pn else ()
                nt = str(c.get("node_type") or "")
                rt = str(c.get("relationship_type") or "")
            else:
                continue
            for key_prop_name in pnames:
                if key_prop_name:
                    key_covered.add((nt or "", rt or "", key_prop_name))

        def _skip_required_migration(key: tuple[str, str, str]) -> bool:
            return key in seen_existence or key in key_covered

        for node in data.get("node_types") or []:
            if not isinstance(node, dict):
                continue
            label = node.get("label")
            if not label:
                continue
            for prop in node.get("properties") or []:
                if not isinstance(prop, dict):
                    continue
                if prop.get("required") is not True:
                    continue
                pname = prop.get("name")
                if not pname:
                    continue
                key = (label, "", pname)
                if _skip_required_migration(key):
                    prop["required"] = False
                    continue
                constraints.append(
                    {
                        "type": GraphConstraintType.EXISTENCE.value,
                        "node_type": label,
                        "property_names": (pname,),
                        "relationship_type": None,
                    }
                )
                seen_existence.add(key)
                prop["required"] = False

        node_types_in = data.get("node_types") or []
        if node_types_in:
            node_types_list = list(node_types_in)
            for i, node in enumerate(node_types_list):
                if not isinstance(node, NodeType):
                    continue
                label = node.label
                if not label:
                    continue
                new_props: list[PropertyType] = []
                for prop in node.properties:
                    if not _property_type_required_is_true(prop):
                        new_props.append(prop)
                        continue
                    pname = prop.name
                    if not pname:
                        new_props.append(prop)
                        continue
                    key = (label, "", pname)
                    if _skip_required_migration(key):
                        new_props.append(prop.model_copy(update={"required": False}))
                        continue
                    constraints.append(
                        {
                            "type": GraphConstraintType.EXISTENCE.value,
                            "node_type": label,
                            "property_names": (pname,),
                            "relationship_type": None,
                        }
                    )
                    seen_existence.add(key)
                    new_props.append(prop.model_copy(update={"required": False}))
                node_types_list[i] = node.model_copy(update={"properties": new_props})
            data["node_types"] = tuple(node_types_list)

        for rel in data.get("relationship_types") or []:
            if not isinstance(rel, dict):
                continue
            rlabel = rel.get("label")
            if not rlabel:
                continue
            for prop in rel.get("properties") or []:
                if not isinstance(prop, dict):
                    continue
                if prop.get("required") is not True:
                    continue
                pname = prop.get("name")
                if not pname:
                    continue
                key = ("", rlabel, pname)
                if _skip_required_migration(key):
                    prop["required"] = False
                    continue
                constraints.append(
                    {
                        "type": GraphConstraintType.EXISTENCE.value,
                        "node_type": "",
                        "property_names": (pname,),
                        "relationship_type": rlabel,
                    }
                )
                seen_existence.add(key)
                prop["required"] = False

        rel_types_in = data.get("relationship_types") or []
        if rel_types_in:
            rel_types_list = list(rel_types_in)
            for i, rel in enumerate(rel_types_list):
                if not isinstance(rel, RelationshipType):
                    continue
                rlabel = rel.label
                if not rlabel:
                    continue
                rel_new_props: list[PropertyType] = []
                for prop in rel.properties:
                    if not _property_type_required_is_true(prop):
                        rel_new_props.append(prop)
                        continue
                    pname = prop.name
                    if not pname:
                        rel_new_props.append(prop)
                        continue
                    key = ("", rlabel, pname)
                    if _skip_required_migration(key):
                        rel_new_props.append(
                            prop.model_copy(update={"required": False})
                        )
                        continue
                    constraints.append(
                        {
                            "type": GraphConstraintType.EXISTENCE.value,
                            "node_type": "",
                            "property_names": (pname,),
                            "relationship_type": rlabel,
                        }
                    )
                    seen_existence.add(key)
                    rel_new_props.append(prop.model_copy(update={"required": False}))
                rel_types_list[i] = rel.model_copy(update={"properties": rel_new_props})
            data["relationship_types"] = tuple(rel_types_list)

        data["constraints"] = tuple(constraints)
        return data

    @model_validator(mode="after")
    def validate_patterns_against_node_and_rel_types(self) -> Self:
        self._node_type_index = {node.label: node for node in self.node_types}
        self._relationship_type_index = (
            {r.label: r for r in self.relationship_types}
            if self.relationship_types
            else {}
        )

        relationship_types = self.relationship_types
        patterns = self.patterns

        if patterns:
            if not relationship_types:
                raise SchemaValidationError(
                    "Relationship types must also be provided when using patterns."
                )
            for entity1, relation, entity2 in patterns:
                if entity1 not in self._node_type_index:
                    raise SchemaValidationError(
                        f"Node type '{entity1}' is not defined in the provided node_types."
                    )
                if relation not in self._relationship_type_index:
                    raise SchemaValidationError(
                        f"Relationship type '{relation}' is not defined in the provided relationship_types."
                    )
                if entity2 not in self._node_type_index:
                    raise ValueError(
                        f"Node type '{entity2}' is not defined in the provided node_types."
                    )

        return self

    @model_validator(mode="after")
    def validate_no_duplicate_relationship_types(self) -> Self:
        """Reject duplicate ``relationship_types`` labels.

        In Neo4j a relationship type is global per name, so two entries sharing
        the same ``label`` describe the same type and are an invalid model. This
        check runs before constraint validation so the resulting error is the
        clear duplicate-label message rather than a misleading "undefined
        property" constraint error produced by the last-write-wins index.
        """
        seen: dict[str, list[RelationshipType]] = {}
        for rel in self.relationship_types:
            seen.setdefault(rel.label, []).append(rel)
        duplicates = {
            label: entries for label, entries in seen.items() if len(entries) > 1
        }
        if duplicates:
            raise SchemaValidationError(
                _format_duplicate_relationship_types_error(duplicates)
            )
        return self

    @model_validator(mode="after")
    def validate_no_duplicate_node_types(self) -> Self:
        """Reject duplicate ``node_types`` labels.

        In Neo4j a node label is global per name, so two entries sharing the
        same ``label`` describe the same type and are an invalid model. This
        check runs before constraint validation so the resulting error is the
        clear duplicate-label message rather than a misleading "undefined
        property" constraint error produced by the last-write-wins index.
        """
        seen: dict[str, list[NodeType]] = {}
        for node in self.node_types:
            seen.setdefault(node.label, []).append(node)
        duplicates = {
            label: entries for label, entries in seen.items() if len(entries) > 1
        }
        if duplicates:
            raise SchemaValidationError(_format_duplicate_node_types_error(duplicates))
        return self

    @model_validator(mode="after")
    def validate_additional_parameters(self) -> Self:
        if (
            self.additional_patterns is False
            and self.additional_relationship_types is True
        ):
            raise ValueError(
                "`additional_relationship_types` must be set to False when using `additional_patterns=False`"
            )
        return self

    @model_validator(mode="after")
    def validate_constraints_against_node_types(self) -> Self:
        if not self.constraints:
            return self
        for constraint in self.constraints:
            if not constraint.property_names:
                raise SchemaValidationError(
                    f"Constraint has no property names: {constraint}. "
                    "At least one property name is required."
                )
            ctype = constraint.type
            if isinstance(ctype, str):
                ctype = GraphConstraintType(ctype)

            if ctype in (
                GraphConstraintType.UNIQUENESS,
                GraphConstraintType.EXISTENCE,
                GraphConstraintType.KEY,
            ):
                _validate_constraint_property_defined(
                    constraint,
                    node_type_index=self._node_type_index,
                    relationship_type_index=self._relationship_type_index,
                    kind=ctype,
                )
        return self

    @model_validator(mode="after")
    def validate_constraints_uniqueness_key_exclusivity(self) -> Self:
        """Neo4j: property uniqueness and key constraints cannot share the same schema."""
        node_uniqueness: set[tuple[str, tuple[str, ...]]] = set()
        node_key: set[tuple[str, tuple[str, ...]]] = set()
        rel_uniqueness: set[tuple[str, tuple[str, ...]]] = set()
        rel_key: set[tuple[str, tuple[str, ...]]] = set()
        for c in self.constraints:
            ct = c.type
            if isinstance(ct, str):
                ct = GraphConstraintType(ct)
            has_node = bool(c.node_type and str(c.node_type).strip())
            has_rel = bool(c.relationship_type and str(c.relationship_type).strip())
            if ct == GraphConstraintType.UNIQUENESS:
                if has_node:
                    assert c.node_type is not None
                    node_uniqueness.add((c.node_type, c.property_names))
                elif has_rel:
                    assert c.relationship_type is not None
                    rel_uniqueness.add((c.relationship_type, c.property_names))
            elif ct == GraphConstraintType.KEY:
                if has_node:
                    assert c.node_type is not None
                    node_key.add((c.node_type, c.property_names))
                elif has_rel:
                    assert c.relationship_type is not None
                    rel_key.add((c.relationship_type, c.property_names))
        node_overlap = node_uniqueness & node_key
        if node_overlap:
            nt, pns = next(iter(node_overlap))
            raise SchemaValidationError(
                f"UNIQUENESS and KEY constraints cannot apply to the same node type "
                f"and properties ({nt!r}, {pns!r})."
            )
        rel_overlap = rel_uniqueness & rel_key
        if rel_overlap:
            rt, pns = next(iter(rel_overlap))
            raise SchemaValidationError(
                f"UNIQUENESS and KEY constraints cannot apply to the same relationship type "
                f"and properties ({rt!r}, {pns!r})."
            )
        return self

    @model_validator(mode="after")
    def validate_constraints_key_existence_exclusivity(self) -> Self:
        """KEY subsumes EXISTENCE: redundant EXISTENCE on KEY-covered properties is invalid."""
        node_key_props: dict[str, set[str]] = {}
        rel_key_props: dict[str, set[str]] = {}
        for c in self.constraints:
            ct = c.type
            if isinstance(ct, str):
                ct = GraphConstraintType(ct)
            if ct != GraphConstraintType.KEY:
                continue
            has_node = bool(c.node_type and str(c.node_type).strip())
            has_rel = bool(c.relationship_type and str(c.relationship_type).strip())
            if has_node:
                assert c.node_type is not None
                node_key_props.setdefault(c.node_type, set()).update(c.property_names)
            elif has_rel:
                assert c.relationship_type is not None
                rel_key_props.setdefault(c.relationship_type, set()).update(
                    c.property_names
                )
        for c in self.constraints:
            ct = c.type
            if isinstance(ct, str):
                ct = GraphConstraintType(ct)
            if ct != GraphConstraintType.EXISTENCE:
                continue
            pname = c.property_names[0]
            has_node = bool(c.node_type and str(c.node_type).strip())
            has_rel = bool(c.relationship_type and str(c.relationship_type).strip())
            if has_node:
                assert c.node_type is not None
                if pname in node_key_props.get(c.node_type, set()):
                    raise SchemaValidationError(
                        f"EXISTENCE and KEY constraints cannot apply to the same node type "
                        f"and property ({c.node_type!r}, {pname!r})."
                    )
            elif has_rel:
                assert c.relationship_type is not None
                if pname in rel_key_props.get(c.relationship_type, set()):
                    raise SchemaValidationError(
                        f"EXISTENCE and KEY constraints cannot apply to the same "
                        f"relationship type and property "
                        f"({c.relationship_type!r}, {pname!r})."
                    )
        return self

    def node_type_from_label(self, label: str) -> Optional[NodeType]:
        return self._node_type_index.get(label)

    def relationship_type_from_label(self, label: str) -> Optional[RelationshipType]:
        return self._relationship_type_index.get(label)

    def existence_property_names_for_node(self, label: str) -> set[str]:
        """Property names that have an EXISTENCE constraint for this node label."""
        names: set[str] = set()
        for c in self.constraints:
            ct = c.type
            if isinstance(ct, str):
                ct = GraphConstraintType(ct)
            if ct != GraphConstraintType.EXISTENCE:
                continue
            if c.node_type == label and not (
                c.relationship_type and str(c.relationship_type).strip()
            ):
                names.update(c.property_names)
        return names

    def existence_property_names_for_relationship(self, rel_label: str) -> set[str]:
        """Property names that have an EXISTENCE constraint for this relationship type."""
        names: set[str] = set()
        for c in self.constraints:
            ct = c.type
            if isinstance(ct, str):
                ct = GraphConstraintType(ct)
            if ct != GraphConstraintType.EXISTENCE:
                continue
            if c.relationship_type == rel_label:
                names.update(c.property_names)
        return names

    def key_property_names_for_node(self, label: str) -> set[str]:
        """Property names under a KEY constraint for this node label (Neo4j NODE KEY)."""
        names: set[str] = set()
        for c in self.constraints:
            ct = c.type
            if isinstance(ct, str):
                ct = GraphConstraintType(ct)
            if ct != GraphConstraintType.KEY:
                continue
            if c.node_type == label and not (
                c.relationship_type and str(c.relationship_type).strip()
            ):
                names.update(c.property_names)
        return names

    def key_property_names_for_relationship(self, rel_label: str) -> set[str]:
        """Property names under a KEY constraint for this relationship type (Neo4j RELATIONSHIP KEY)."""
        names: set[str] = set()
        for c in self.constraints:
            ct = c.type
            if isinstance(ct, str):
                ct = GraphConstraintType(ct)
            if ct != GraphConstraintType.KEY:
                continue
            if c.relationship_type == rel_label:
                names.update(c.property_names)
        return names

    def uniqueness_property_names_for_node(self, label: str) -> set[str]:
        """Property names under a UNIQUENESS constraint for this node label."""
        names: set[str] = set()
        for c in self.constraints:
            ct = c.type
            if isinstance(ct, str):
                ct = GraphConstraintType(ct)
            if ct != GraphConstraintType.UNIQUENESS:
                continue
            if c.node_type == label:
                names.update(c.property_names)
        return names

    def uniqueness_property_names_for_relationship(self, rel_label: str) -> set[str]:
        """Property names under a UNIQUENESS constraint for this relationship type."""
        names: set[str] = set()
        for c in self.constraints:
            ct = c.type
            if isinstance(ct, str):
                ct = GraphConstraintType(ct)
            if ct != GraphConstraintType.UNIQUENESS:
                continue
            if c.relationship_type == rel_label:
                names.update(c.property_names)
        return names

    def mandatory_property_names_for_node(self, label: str) -> set[str]:
        """Property names required to be present (non-null): EXISTENCE or KEY constraints."""
        return self.existence_property_names_for_node(
            label
        ) | self.key_property_names_for_node(label)

    def mandatory_property_names_for_relationship(self, rel_label: str) -> set[str]:
        """Property names required to be present (non-null): EXISTENCE or KEY constraints."""
        return self.existence_property_names_for_relationship(
            rel_label
        ) | self.key_property_names_for_relationship(rel_label)

    @classmethod
    def model_json_schema(cls, **kwargs: Any) -> dict[str, Any]:  # type: ignore[override]
        """Override for structured output compatibility.

        OpenAI requires:
        - additionalProperties: false on all objects
        - All properties must be in required array

        VertexAI requires:
        - No 'const' keyword (convert to enum with single value)

        Prefer :class:`~neo4j_graphrag.components.graph_schema_extraction.GraphSchemaExtractionOutput`
        for schema-from-text structured output (leaner schema).
        """
        schema = super().model_json_schema(**kwargs)
        make_strict_json_schema_for_structured_output(schema)
        return schema

    @classmethod
    def from_extraction_output(cls, dto: GraphSchemaExtractionOutput) -> Self:
        """Build a :class:`GraphSchema` from :class:`GraphSchemaExtractionOutput`.

        Applies the same cross-reference filtering and validation as
        :class:`SchemaFromTextExtractor`.
        """
        from neo4j_graphrag.components.graph_schema_extraction import (
            GraphSchemaExtractionOutput,
            wire_extraction_constraints_for_graph_schema,
        )

        if not isinstance(dto, GraphSchemaExtractionOutput):
            raise TypeError(
                f"Expected GraphSchemaExtractionOutput, got {type(dto).__name__}"
            )
        payload = dto.model_dump(mode="python")
        payload["constraints"] = wire_extraction_constraints_for_graph_schema(
            payload.get("constraints") or []
        )
        return cast(Self, validate_extraction_dict_to_graph_schema(payload))

    @classmethod
    def create_empty(cls) -> Self:
        return cls(node_types=tuple())

    def save(
        self,
        file_path: Union[str, Path],
        overwrite: bool = False,
        format: Optional[FileFormat] = None,
    ) -> None:
        """
        Save the schema configuration to file.

        Args:
            file_path (str): The path where the schema configuration will be saved.
            overwrite (bool): If set to True, existing file will be overwritten. Default to False.
            format (Optional[FileFormat]): The file format to save the schema configuration into. By default, it is inferred from file_path extension.
        """
        data = self.model_dump(mode="json")
        file_handler = FileHandler()
        file_handler.write(data, file_path, overwrite=overwrite, format=format)

    def store_as_json(
        self, file_path: Union[str, Path], overwrite: bool = False
    ) -> None:
        warnings.warn(
            "Use .save(..., format=FileFormat.JSON) instead. This method will be removed in version 2.0.",
            DeprecationWarning,
        )
        return self.save(file_path, overwrite=overwrite, format=FileFormat.JSON)

    def store_as_yaml(
        self, file_path: Union[str, Path], overwrite: bool = False
    ) -> None:
        warnings.warn(
            "Use .save(..., format=FileFormat.YAML) instead. This method will be removed in version 2.0.",
            DeprecationWarning,
        )
        return self.save(file_path, overwrite=overwrite, format=FileFormat.YAML)

    @classmethod
    def from_file(
        cls, file_path: Union[str, Path], format: Optional[FileFormat] = None
    ) -> Self:
        """
        Load a schema configuration from a file (either JSON or YAML).

        The file format is automatically detected based on the file extension,
        unless the format parameter is set.

        Args:
            file_path (Union[str, Path]): The path to the schema configuration file.
            format (Optional[FileFormat]): The format of the schema configuration file (json or yaml).

        Returns:
            GraphSchema: The loaded schema configuration.
        """
        file_path = Path(file_path)
        file_handler = FileHandler()
        try:
            data = file_handler.read(file_path, format=format)
        except ValueError:
            raise

        try:
            return cls.model_validate(data)
        except ValidationError as e:
            raise SchemaValidationError(str(e)) from e


class BaseSchemaBuilder(Component):
    async def run(self, *args: Any, **kwargs: Any) -> GraphSchema:
        raise NotImplementedError()


class SchemaBuilder(BaseSchemaBuilder):
    """
    A builder class for constructing GraphSchema objects from given entities,
    relations, and their interrelationships defined in a potential schema.

    Example:

    .. code-block:: python

        from neo4j_graphrag.components.schema import (
            SchemaBuilder,
            NodeType,
            PropertyType,
            RelationshipType,
        )
        from neo4j_graphrag.experimental.pipeline import Pipeline

        node_types = [
            NodeType(
                label="PERSON",
                description="An individual human being.",
                properties=[
                    PropertyType(
                        name="name", type="STRING", description="The name of the person"
                    )
                ],
            ),
            NodeType(
                label="ORGANIZATION",
                description="A structured group of people with a common purpose.",
                properties=[
                    PropertyType(
                        name="name", type="STRING", description="The name of the organization"
                    )
                ],
            ),
        ]
        relationship_types = [
            RelationshipType(
                label="EMPLOYED_BY", description="Indicates employment relationship."
            ),
        ]
        patterns = [
            ("PERSON", "EMPLOYED_BY", "ORGANIZATION"),
        ]
        pipe = Pipeline()
        schema_builder = SchemaBuilder()
        pipe.add_component(schema_builder, "schema_builder")
        pipe_inputs = {
            "schema": {
                "node_types": node_types,
                "relationship_types": relationship_types,
                "patterns": patterns,
            },
            ...
        }
        pipe.run(pipe_inputs)
    """

    @staticmethod
    def create_schema_model(
        node_types: Sequence[NodeType],
        relationship_types: Optional[Sequence[RelationshipType]] = None,
        patterns: Optional[Sequence[Union[Tuple[str, str, str], Pattern]]] = None,
        constraints: Optional[Sequence[ConstraintType]] = None,
        **kwargs: Any,
    ) -> GraphSchema:
        """
        Creates a GraphSchema object from Lists of Entity and Relation objects
        and a Dictionary defining potential relationships.

        Args:
            node_types (Sequence[NodeType]): List or tuple of NodeType objects.
            relationship_types (Optional[Sequence[RelationshipType]]): List or tuple of RelationshipType objects.
            patterns (Optional[Sequence[Tuple[str, str, str]]]): List or tuples of triplets: (source_entity_label, relation_label, target_entity_label).
            kwargs: other arguments passed to GraphSchema validator.

        Returns:
            GraphSchema: A configured schema object.
        """
        try:
            return GraphSchema.model_validate(
                dict(
                    node_types=node_types,
                    relationship_types=relationship_types or (),
                    patterns=patterns or (),
                    constraints=constraints or (),
                    **kwargs,
                )
            )
        except ValidationError as e:
            raise SchemaValidationError() from e

    @validate_call
    async def run(
        self,
        node_types: Sequence[NodeType],
        relationship_types: Optional[Sequence[RelationshipType]] = None,
        patterns: Optional[Sequence[Union[Tuple[str, str, str], Pattern]]] = None,
        constraints: Optional[Sequence[ConstraintType]] = None,
        **kwargs: Any,
    ) -> GraphSchema:
        """
        Asynchronously constructs and returns a GraphSchema object.

        Args:
            node_types (Sequence[NodeType]): Sequence of NodeType objects.
            relationship_types (Sequence[RelationshipType]): Sequence of RelationshipType objects.
            patterns (Optional[Sequence[Tuple[str, str, str]]]): Sequence of triplets: (source_entity_label, relation_label, target_entity_label).

        Returns:
            GraphSchema: A configured schema object, constructed asynchronously.
        """
        return self.create_schema_model(
            node_types,
            relationship_types,
            patterns,
            constraints,
            **kwargs,
        )


def _extraction_filter_invalid_patterns(
    patterns: Any,
    node_types: List[Dict[str, Any]],
    relationship_types: Optional[List[Dict[str, Any]]] = None,
) -> Any:
    """Filter out patterns that reference undefined node or relationship types."""
    if not node_types:
        logging.info(
            "Filtering out all patterns because no node types are defined. "
            "Patterns reference node types that must be defined."
        )
        return []

    if not relationship_types:
        logging.info(
            "Filtering out all patterns because no relationship types are defined. "
            "GraphSchema validation requires relationship_types when patterns are provided."
        )
        return []

    valid_node_labels = {node_type["label"] for node_type in node_types}
    valid_relationship_labels = {rel_type["label"] for rel_type in relationship_types}

    filtered_patterns = []
    for pattern in patterns:
        if isinstance(pattern, dict):
            if not all(k in pattern for k in ("source", "relationship", "target")):
                continue
            entity1 = pattern["source"]
            relation = pattern["relationship"]
            entity2 = pattern["target"]
        elif isinstance(pattern, (list, tuple)):
            if len(pattern) != 3:
                continue
            entity1, relation, entity2 = pattern
        elif isinstance(pattern, Pattern):
            entity1, relation, entity2 = pattern
        else:
            continue

        if (
            entity1 in valid_node_labels
            and entity2 in valid_node_labels
            and relation in valid_relationship_labels
        ):
            filtered_patterns.append(pattern)
        else:
            entity1_valid = entity1 in valid_node_labels
            entity2_valid = entity2 in valid_node_labels
            relation_valid = relation in valid_relationship_labels

            logging.info(
                f"Filtering out invalid pattern: {pattern}. "
                f"Entity1 '{entity1}' valid: {entity1_valid}, "
                f"Entity2 '{entity2}' valid: {entity2_valid}, "
                f"Relation '{relation}' valid: {relation_valid}"
            )

    return filtered_patterns


def _extraction_constraint_property_names(constraint: Dict[str, Any]) -> list[str]:
    """Resolve property_names from either property_names or property_name."""
    pns = constraint.get("property_names") or []
    if pns:
        return list(pns) if not isinstance(pns, list) else pns
    pn = constraint.get("property_name") or ""
    return [pn] if pn else []


def _extraction_filter_invalid_constraints(
    constraints: List[Dict[str, Any]],
    node_types: List[Dict[str, Any]],
    relationship_types: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Filter constraints that reference unknown types or invalid properties."""
    if not constraints:
        return []

    node_type_properties: Dict[str, set[str]] = {}
    for node_type_dict in node_types:
        label = node_type_dict.get("label")
        if label:
            properties = node_type_dict.get("properties", [])
            property_names = {p.get("name") for p in properties if p.get("name")}
            node_type_properties[label] = property_names

    rel_type_properties: Dict[str, set[str]] = {}
    for rel_dict in relationship_types or []:
        label = rel_dict.get("label")
        if label:
            properties = rel_dict.get("properties", [])
            property_names = {p.get("name") for p in properties if p.get("name")}
            rel_type_properties[label] = property_names

    valid_node_labels = set(node_type_properties.keys())
    valid_rel_labels = set(rel_type_properties.keys())

    def _all_properties_valid(
        prop_names: list[str], valid: set[str], entity_label: str, entity_kind: str
    ) -> bool:
        for pn in prop_names:
            if pn not in valid:
                logging.info(
                    f"Filtering out constraint (has invalid property). "
                    f"Property '{pn}' does not exist on {entity_kind} '{entity_label}'. "
                    f"Valid properties: {valid}"
                )
                return False
        return True

    filtered_constraints = []
    for constraint in constraints:
        ctype = constraint.get("type")
        if ctype not in (
            GraphConstraintType.UNIQUENESS.value,
            GraphConstraintType.EXISTENCE.value,
            GraphConstraintType.KEY.value,
        ):
            logging.info(
                f"Filtering out constraint: {constraint}. "
                f"Unsupported constraint type (expected UNIQUENESS, EXISTENCE, or KEY)."
            )
            continue

        prop_names = _extraction_constraint_property_names(constraint)
        if not prop_names:
            logging.info(
                f"Filtering out constraint: {constraint}. No property names provided."
            )
            continue

        if ctype == GraphConstraintType.EXISTENCE.value and len(prop_names) != 1:
            logging.info(
                f"Filtering out constraint: {constraint}. "
                f"EXISTENCE constraint must have exactly one property."
            )
            continue

        if ctype == GraphConstraintType.UNIQUENESS.value:
            node_type = constraint.get("node_type") or ""
            rel_type = constraint.get("relationship_type")
            has_node = bool(str(node_type).strip())
            has_rel = bool(rel_type and str(rel_type).strip())
            if has_node == has_rel:
                logging.info(
                    f"Filtering out constraint: {constraint}. "
                    f"UNIQUENESS requires exactly one of node_type or relationship_type."
                )
                continue
            if has_node:
                if node_type not in valid_node_labels:
                    logging.info(
                        f"Filtering out constraint: {constraint}. "
                        f"Node type '{node_type}' is not valid. Valid node types: {valid_node_labels}"
                    )
                    continue
                if not _all_properties_valid(
                    prop_names,
                    node_type_properties.get(node_type, set()),
                    node_type,
                    "node type",
                ):
                    continue
            else:
                assert rel_type is not None
                if rel_type not in valid_rel_labels:
                    logging.info(
                        f"Filtering out constraint: {constraint}. "
                        f"Relationship type '{rel_type}' is not valid. "
                        f"Valid relationship types: {valid_rel_labels}"
                    )
                    continue
                if not _all_properties_valid(
                    prop_names,
                    rel_type_properties.get(rel_type, set()),
                    rel_type,
                    "relationship type",
                ):
                    continue
            filtered_constraints.append(constraint)
            continue

        # EXISTENCE or KEY
        node_type = constraint.get("node_type") or ""
        rel_type = constraint.get("relationship_type")
        has_node = bool(str(node_type).strip())
        has_rel = bool(rel_type and str(rel_type).strip())
        if has_node == has_rel:
            logging.info(
                f"Filtering out constraint: {constraint}. "
                f"{ctype} requires exactly one of node_type or relationship_type."
            )
            continue
        if has_node:
            if node_type not in valid_node_labels:
                logging.info(
                    f"Filtering out constraint: {constraint}. "
                    f"Node type '{node_type}' is not valid. Valid node types: {valid_node_labels}"
                )
                continue
            if not _all_properties_valid(
                prop_names,
                node_type_properties.get(node_type, set()),
                node_type,
                "node type",
            ):
                continue
            filtered_constraints.append(constraint)
        else:
            assert rel_type is not None
            if rel_type not in valid_rel_labels:
                logging.info(
                    f"Filtering out constraint: {constraint}. "
                    f"Relationship type '{rel_type}' is not valid. "
                    f"Valid relationship types: {valid_rel_labels}"
                )
                continue
            if not _all_properties_valid(
                prop_names,
                rel_type_properties.get(rel_type, set()),
                rel_type,
                "relationship type",
            ):
                continue
            filtered_constraints.append(constraint)

    return filtered_constraints


def _extraction_drop_constraints_subsumed_by_key(
    constraints: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Drop EXISTENCE and UNIQUENESS constraints made redundant by a KEY.

    A KEY implies both existence and uniqueness of its properties, and
    :class:`GraphSchema` rejects an EXISTENCE on a KEY property or a UNIQUENESS on
    the same properties as a KEY. LLMs still emit these combinations despite the
    prompt rules, so the redundant constraint is dropped rather than failing the
    whole extraction. Expects constraints already cleaned by
    :func:`_extraction_filter_invalid_constraints` (exactly one of ``node_type``
    or ``relationship_type`` set).
    """

    def _scope(constraint: Dict[str, Any]) -> tuple[str, str]:
        node_type = constraint.get("node_type") or ""
        if str(node_type).strip():
            return ("node type", node_type)
        return ("relationship type", constraint.get("relationship_type") or "")

    key_props: Dict[tuple[str, str], set[str]] = {}
    key_prop_sets: Dict[tuple[str, str], set[frozenset[str]]] = {}
    for constraint in constraints:
        if constraint.get("type") != GraphConstraintType.KEY.value:
            continue
        scope = _scope(constraint)
        prop_names = _extraction_constraint_property_names(constraint)
        key_props.setdefault(scope, set()).update(prop_names)
        key_prop_sets.setdefault(scope, set()).add(frozenset(prop_names))

    if not key_props:
        return constraints

    kept_constraints = []
    for constraint in constraints:
        ctype = constraint.get("type")
        scope = _scope(constraint)
        prop_names = _extraction_constraint_property_names(constraint)
        if ctype == GraphConstraintType.EXISTENCE.value and set(prop_names) <= (
            key_props.get(scope, set())
        ):
            logger.info(
                f"Filtering out constraint: {constraint}. "
                f"EXISTENCE is implied by a KEY on {scope[0]} '{scope[1]}'."
            )
            continue
        if ctype == GraphConstraintType.UNIQUENESS.value and frozenset(
            prop_names
        ) in key_prop_sets.get(scope, set()):
            logger.info(
                f"Filtering out constraint: {constraint}. "
                f"UNIQUENESS is implied by a KEY on the same properties of "
                f"{scope[0]} '{scope[1]}'."
            )
            continue
        kept_constraints.append(constraint)

    return kept_constraints


def _extraction_apply_cross_reference_filters(
    extracted_node_types: List[Dict[str, Any]],
    extracted_relationship_types: Optional[List[Dict[str, Any]]],
    extracted_patterns: Any,
    extracted_constraints: Optional[List[Dict[str, Any]]],
) -> tuple[Any, Optional[List[Dict[str, Any]]]]:
    if extracted_patterns:
        extracted_patterns = _extraction_filter_invalid_patterns(
            extracted_patterns,
            extracted_node_types,
            extracted_relationship_types,
        )

    if extracted_constraints:
        extracted_constraints = _extraction_filter_invalid_constraints(
            extracted_constraints,
            extracted_node_types,
            extracted_relationship_types,
        )
        extracted_constraints = _extraction_drop_constraints_subsumed_by_key(
            extracted_constraints
        )

    return extracted_patterns, extracted_constraints


def _merge_duplicate_labeled_types(
    type_entries: Optional[List[Dict[str, Any]]],
    *,
    kind: str,
    scope_sentence: str,
) -> Optional[List[Dict[str, Any]]]:
    """Merge schema types that share the same label into a single entry.

    Properties are unioned and de-duplicated by name in first-occurrence order
    (the first definition wins on a name conflict); non-property fields
    (e.g. ``description``, ``additional_properties``) keep the first entry's
    values. Entries that are not dicts or have no usable label are left in
    place untouched. Output ordering is deterministic.

    ``kind`` is the singular noun phrase used in the warning (``"node type"``
    or ``"relationship type"``). ``scope_sentence`` explains why the label is
    global.
    """
    if not type_entries:
        return type_entries

    merged: List[Dict[str, Any]] = []
    index_by_label: Dict[str, int] = {}
    merged_labels: set[str] = set()

    for entry in type_entries:
        label = entry.get("label") if isinstance(entry, dict) else None
        if not isinstance(entry, dict) or not label:
            merged.append(entry)
            continue

        if label not in index_by_label:
            new_entry = dict(entry)
            new_entry["properties"] = list(entry.get("properties") or [])
            index_by_label[label] = len(merged)
            merged.append(new_entry)
            continue

        merged_labels.add(label)
        existing = merged[index_by_label[label]]
        existing_props: List[Dict[str, Any]] = existing["properties"]
        existing_names = {
            p.get("name")
            for p in existing_props
            if isinstance(p, dict) and p.get("name")
        }
        for prop in entry.get("properties") or []:
            name = prop.get("name") if isinstance(prop, dict) else None
            if name and name in existing_names:
                continue
            existing_props.append(prop)
            if name:
                existing_names.add(name)

    for label in sorted(merged_labels):
        logger.warning(
            f"Reconciled duplicate {kind} '{label}' from the "
            f"extracted schema into a single definition (union of properties). "
            f"{scope_sentence}"
        )

    return merged


def _merge_duplicate_relationship_types(
    rel_types: Optional[List[Dict[str, Any]]],
) -> Optional[List[Dict[str, Any]]]:
    """Merge relationship types that share the same label into a single entry.

    Neo4j relationship types are global per name, so an LLM-extracted schema that
    lists the same relationship type more than once must be reconciled into one
    definition. Properties are unioned and de-duplicated by name in
    first-occurrence order (the first definition wins on a name conflict);
    non-property fields (e.g. ``description``, ``additional_properties``) keep the
    first entry's values. Entries that are not dicts or have no usable label are
    left in place untouched. Output ordering is deterministic.
    """
    return _merge_duplicate_labeled_types(
        rel_types,
        kind="relationship type",
        scope_sentence=(
            "Neo4j relationship types are global per name, so a type cannot be "
            "defined more than once."
        ),
    )


def _merge_duplicate_node_types(
    node_types: Optional[List[Dict[str, Any]]],
) -> Optional[List[Dict[str, Any]]]:
    """Merge node types that share the same label into a single entry.

    Neo4j node labels are global per name, so an LLM-extracted schema that
    lists the same node type more than once must be reconciled into one
    definition. Properties are unioned and de-duplicated by name in
    first-occurrence order (the first definition wins on a name conflict);
    non-property fields (e.g. ``description``, ``additional_properties``) keep the
    first entry's values. Entries that are not dicts or have no usable label are
    left in place untouched. Output ordering is deterministic.
    """
    return _merge_duplicate_labeled_types(
        node_types,
        kind="node type",
        scope_sentence=(
            "Neo4j node labels are global per name, so a type cannot be "
            "defined more than once."
        ),
    )


def validate_extraction_dict_to_graph_schema(
    extracted_schema: Dict[str, Any],
) -> GraphSchema:
    """Cross-reference filter and build :class:`GraphSchema` from an extraction dict.

    Used by :meth:`GraphSchema.from_extraction_output` and
    :class:`SchemaFromTextExtractor` (V1 and V2). Does not require a configured LLM.
    """
    node_types = (
        _merge_duplicate_node_types(extracted_schema.get("node_types") or []) or []
    )
    rel_types = _merge_duplicate_relationship_types(
        extracted_schema.get("relationship_types")
    )
    patterns = extracted_schema.get("patterns")
    constraints = extracted_schema.get("constraints")

    patterns, constraints = _extraction_apply_cross_reference_filters(
        node_types, rel_types, patterns, constraints
    )

    try:
        schema = GraphSchema.model_validate(
            {
                "node_types": node_types,
                "relationship_types": rel_types,
                "patterns": patterns,
                "constraints": constraints or [],
            }
        )
        logger.debug(f"Extracted schema: {schema}")
        return schema
    except ValidationError as e:
        raise SchemaExtractionError(
            f"LLM response does not conform to GraphSchema: {str(e)}"
        ) from e


class SchemaFromTextExtractor(BaseSchemaBuilder):
    """
    A component for constructing GraphSchema objects from the output of an LLM after
    automatic schema extraction from text.

    Args:
        llm (LLMInterface): The language model to use for schema extraction.
        prompt_template (Optional[PromptTemplate]): A custom prompt template to use for extraction.
        llm_params (Optional[Dict[str, Any]]): Additional parameters passed to the LLM.
        use_structured_output (bool): Whether to use structured output (LLMInterfaceV2) with
            :class:`~neo4j_graphrag.components.graph_schema_extraction.GraphSchemaExtractionOutput`.
            Only supported for OpenAILLM and VertexAILLM. Defaults to False (uses V1 prompt-based JSON extraction).
        max_input_chars (Optional[int]): Limit the document text sent to the LLM
            to 100,000 characters by default, including excerpt separators.
            Longer input is sampled at evenly spaced positions. Set to None
            to use the full input. Instructions and examples are excluded.

    Example with V1 (default, prompt-based JSON):

    .. code-block:: python

        from neo4j_graphrag.components.schema import SchemaFromTextExtractor
        from neo4j_graphrag.llm import OpenAILLM

        llm = OpenAILLM(
            model_name="gpt-5",
            model_params={"max_completion_tokens": 16000, "reasoning_effort": "low"},
        )
        extractor = SchemaFromTextExtractor(llm=llm)

    Example with V2 (structured output):

    .. code-block:: python

        from neo4j_graphrag.components.schema import SchemaFromTextExtractor
        from neo4j_graphrag.llm import OpenAILLM

        llm = OpenAILLM(model_name="gpt-5")
        extractor = SchemaFromTextExtractor(llm=llm, use_structured_output=True)
    """

    def __init__(
        self,
        llm: LLMInterface,
        prompt_template: Optional[PromptTemplate] = None,
        llm_params: Optional[Dict[str, Any]] = None,
        use_structured_output: bool = False,
        max_input_chars: Optional[int] = DEFAULT_SCHEMA_MAX_INPUT_CHARS,
    ) -> None:
        self._llm: LLMInterface = llm
        self._prompt_template: PromptTemplate = (
            prompt_template or SchemaExtractionTemplate()
        )
        self._llm_params: dict[str, Any] = llm_params or {}
        self.use_structured_output = use_structured_output
        if max_input_chars is not None and max_input_chars < 1:
            raise ValueError("max_input_chars must be positive")
        self.max_input_chars = max_input_chars

        # Validate that structured output is only used with supported LLMs
        if use_structured_output and not llm.supports_structured_output:
            raise ValueError(
                f"Structured output is not supported by {type(llm).__name__}. "
                f"Please use a model that supports structured output, or set use_structured_output=False."
            )

    def _filter_items_without_labels(
        self, items: List[Dict[str, Any]], item_type: str
    ) -> List[Dict[str, Any]]:
        """Filter out items that have no valid labels."""
        filtered_items = []
        for item in items:
            if isinstance(item, str):
                if item and " " not in item and not item.startswith("{"):
                    # Add default property for node types to satisfy min_length=1 constraint
                    # This matches the behavior of NodeType.validate_input_if_string
                    if item_type == "node type":
                        filtered_items.append(
                            {
                                "label": item,
                                "properties": [{"name": "name", "type": "STRING"}],
                                "additional_properties": True,
                            }
                        )
                    else:
                        filtered_items.append({"label": item})
                elif item:
                    logging.info(
                        f"Filtering out {item_type} with invalid label: {item}"
                    )
            elif isinstance(item, dict) and item.get("label"):
                filtered_items.append(item)
            else:
                logging.info(f"Filtering out {item_type} with missing label: {item}")
        return filtered_items

    def _filter_nodes_without_labels(
        self, node_types: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Filter out node types that have no labels."""
        return self._filter_items_without_labels(node_types, "node type")

    def _filter_relationships_without_labels(
        self, relationship_types: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Filter out relationship types that have no labels."""
        return self._filter_items_without_labels(
            relationship_types, "relationship type"
        )

    def _clean_json_content(self, content: str) -> str:
        content = content.strip()

        # Remove markdown code block markers if present
        content = re.sub(r"^```(?:json)?\s*", "", content, flags=re.MULTILINE)
        content = re.sub(r"```\s*$", "", content, flags=re.MULTILINE)

        return content.strip()

    def _parse_llm_response(self, content: str) -> Dict[str, Any]:
        """Parse LLM response into schema dictionary.

        Args:
            content: JSON string from LLM response

        Returns:
            Parsed dictionary

        Raises:
            SchemaExtractionError: If content is not valid JSON
        """
        try:
            result = json.loads(content)
            return cast(Dict[str, Any], result)
        except json.JSONDecodeError as exc:
            raise SchemaExtractionError("LLM response is not valid JSON.") from exc

    def _parse_and_normalize_schema(self, content: str) -> Dict[str, Any]:
        """Parse and normalize V1 schema response (handles lists/dicts).

        V1 (prompt-based) extraction sometimes returns lists instead of dicts.
        This method normalizes the response to always return a dict.

        Args:
            content: JSON string from LLM response

        Returns:
            Normalized schema dictionary

        Raises:
            SchemaExtractionError: If content is not valid JSON or has unexpected format
        """
        extracted_schema = self._parse_llm_response(content)

        # Handle list responses
        if isinstance(extracted_schema, list):
            if len(extracted_schema) == 0:
                logging.info(
                    "LLM returned an empty list for schema. Falling back to empty schema."
                )
                return {}
            elif isinstance(extracted_schema[0], dict):
                return extracted_schema[0]
            else:
                raise SchemaExtractionError(
                    f"Expected a dictionary or list of dictionaries, but got list containing: {type(extracted_schema[0])}"
                )
        elif isinstance(extracted_schema, dict):
            return extracted_schema
        else:
            raise SchemaExtractionError(
                f"Unexpected schema format returned from LLM: {type(extracted_schema)}. Expected a dictionary or list of dictionaries."
            )

    def _apply_v1_filters(self, extracted_schema: Dict[str, Any]) -> Dict[str, Any]:
        """Apply V1-specific filters before cross-reference filtering.

        V1 (prompt-based) extraction requires additional filtering:
        - Remove nodes/relationships without labels
        - Remove nodes with no properties (after property filtering)

        Legacy ``required`` on properties is normalized by :class:`GraphSchema` validation
        (migration to ``EXISTENCE`` constraints). Invalid ``required`` values fail validation
        or are handled by Pydantic coercion where applicable.

        Args:
            extracted_schema: Raw schema dictionary from LLM

        Returns:
            Filtered schema dictionary
        """
        node_types = extracted_schema.get("node_types") or []
        rel_types = extracted_schema.get("relationship_types")

        # Filter items without labels
        node_types = self._filter_nodes_without_labels(node_types)
        if rel_types:
            rel_types = self._filter_relationships_without_labels(rel_types)

        # Filter nodes with no properties (after property filtering)
        # This prevents validation errors from min_length=1 constraint on NodeType.properties
        nodes_before = len(node_types)
        node_types = [
            node for node in node_types if len(node.get("properties", [])) > 0
        ]
        if len(node_types) < nodes_before:
            removed_count = nodes_before - len(node_types)
            logging.info(
                f"Filtered out {removed_count} node type(s) with no properties after property validation."
            )

        extracted_schema["node_types"] = node_types
        extracted_schema["relationship_types"] = rel_types
        return extracted_schema

    async def _run_with_structured_output(self, prompt: str) -> GraphSchema:
        """Extract schema using structured output (V2).

        V2 uses LLMInterfaceV2 with
        :class:`~neo4j_graphrag.components.graph_schema_extraction.GraphSchemaExtractionOutput`
        as ``response_format``, then converts to :class:`GraphSchema`. Requires OpenAI or VertexAI.

        Args:
            prompt: Formatted prompt for schema extraction

        Returns:
            Validated GraphSchema object

        Raises:
            RuntimeError: If LLM is not OpenAILLM or VertexAILLM
            SchemaExtractionError: If LLM generation or validation fails
        """
        from neo4j_graphrag.components.graph_schema_extraction import (
            GraphSchemaExtractionOutput,
        )

        # Capability check
        # This should never happen due to __init__ validation
        if not self._llm.supports_structured_output:
            raise RuntimeError(
                f"Structured output is not supported by {type(self._llm).__name__}"
            )

        # Invoke LLM with structured output
        messages = [LLMMessage(role="user", content=prompt)]
        try:
            llm_result = await self._llm.ainvoke(
                messages,  # type: ignore[arg-type]
                response_format=GraphSchemaExtractionOutput,  # type: ignore[call-arg]
            )
        except LLMGenerationError as e:
            raise SchemaExtractionError("Failed to generate schema from text") from e

        try:
            dto = GraphSchemaExtractionOutput.model_validate(
                self._parse_llm_response(llm_result.content)
            )
        except ValidationError as e:
            raise SchemaExtractionError(
                "LLM response does not conform to GraphSchemaExtractionOutput."
            ) from e

        return GraphSchema.from_extraction_output(dto)

    async def _run_with_prompt_based_extraction(self, prompt: str) -> GraphSchema:
        """Extract schema using prompt-based JSON extraction (V1).

        V1 uses standard LLM prompting with JSON output. This requires additional
        filtering and cleanup compared to V2 structured output.

        Args:
            prompt: Formatted prompt for schema extraction

        Returns:
            Validated GraphSchema object

        Raises:
            LLMGenerationError: If LLM generation fails
            SchemaExtractionError: If parsing or validation fails
        """
        # Invoke LLM
        try:
            response = await self._llm.ainvoke(prompt, **self._llm_params)
            content = response.content
        except LLMGenerationError as e:
            raise LLMGenerationError("Failed to generate schema from text") from e

        # Clean and parse response
        content = self._clean_json_content(content)
        extracted_schema = self._parse_and_normalize_schema(content)

        # Apply V1-specific filtering
        extracted_schema = self._apply_v1_filters(extracted_schema)

        return validate_extraction_dict_to_graph_schema(extracted_schema)

    @validate_call
    async def run(
        self, text: Union[str, List[TextChunk]], examples: str = "", **kwargs: Any
    ) -> GraphSchema:
        """
        Asynchronously extracts the schema from text and returns a GraphSchema object.

        Args:
            text (str | List[TextChunk]): the text from which the schema will be inferred.
            examples (str): examples to guide schema extraction.
        Returns:
            GraphSchema: A configured schema object, extracted automatically and
            constructed asynchronously.
        """
        if isinstance(text, list):
            text = "\n\n".join(chunk.text for chunk in text)
        original_size = len(text)
        if self.max_input_chars is not None and original_size > self.max_input_chars:
            # Keep evenly spaced excerpts, including both ends, in a single LLM call.
            # The budget includes separators, but excludes prompt instructions/examples.
            count = min(3, (self.max_input_chars + 2) // 3)
            size = (self.max_input_chars - 2 * (count - 1)) // count
            excerpts = []
            for i in range(count):
                start = (original_size - size) * i // (count - 1) if count > 1 else 0
                excerpts.append(text[start : start + size])
            text = "\n\n".join(excerpts)
            logger.info(
                "Sampled schema extraction input from %d to %d characters",
                original_size,
                len(text),
            )
        prompt: str = self._prompt_template.format(text=text, examples=examples)

        if self.use_structured_output:
            return await self._run_with_structured_output(prompt)
        else:
            return await self._run_with_prompt_based_extraction(prompt)


class SchemaFromExistingGraphExtractor(BaseSchemaBuilder):
    """A class to build a GraphSchema object from an existing graph.

     Uses the get_structured_schema function to extract existing node labels,
     relationship types, properties and existence constraints.

     By default, the built schema does not allow any additional item (property,
     node label, relationship type or pattern).

    Args:
         driver (neo4j.Driver): connection to the neo4j database.
         additional_properties (bool, default False): see GraphSchema
         additional_node_types (bool, default False): see GraphSchema
         additional_relationship_types (bool, default False): see GraphSchema:
         additional_patterns (bool, default False): see GraphSchema:
         neo4j_database (Optional | str): name of the neo4j database to use
    """

    def __init__(
        self,
        driver: neo4j.Driver,
        additional_properties: bool | None = None,
        additional_node_types: bool | None = None,
        additional_relationship_types: bool | None = None,
        additional_patterns: bool | None = None,
        neo4j_database: Optional[str] = None,
    ) -> None:
        self.driver = driver
        self.database = neo4j_database

        self.additional_properties = additional_properties
        self.additional_node_types = additional_node_types
        self.additional_relationship_types = additional_relationship_types
        self.additional_patterns = additional_patterns

    @staticmethod
    def _extract_graph_constraints_from_metadata(
        structured_schema: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Build EXISTENCE / KEY / UNIQUENESS constraint dicts from Neo4j ``SHOW CONSTRAINTS`` metadata."""
        schema_metadata = structured_schema.get("metadata", {})
        result: list[dict[str, Any]] = []
        seen: set[tuple[str, ...]] = set()

        for constraint in schema_metadata.get("constraint", []):
            ctype = constraint.get("type")
            properties = constraint.get("properties") or []
            labels = constraint.get("labelsOrTypes") or []
            if not properties or not labels:
                continue
            props_tuple = tuple(properties)
            lab = labels[0]

            if ctype == "NODE_PROPERTY_EXISTENCE":
                dedupe_key = ("EXISTENCE", "NODE", lab, "", *props_tuple)
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)
                result.append(
                    {
                        "type": GraphConstraintType.EXISTENCE.value,
                        "node_type": lab,
                        "property_name": properties[0],
                        "property_names": props_tuple,
                        "relationship_type": None,
                    }
                )
            elif ctype == "NODE_KEY":
                dedupe_key = ("KEY", "NODE", lab, "", *props_tuple)
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)
                result.append(
                    {
                        "type": GraphConstraintType.KEY.value,
                        "node_type": lab,
                        "property_name": properties[0],
                        "property_names": props_tuple,
                        "relationship_type": None,
                    }
                )
            elif ctype == "RELATIONSHIP_PROPERTY_EXISTENCE":
                dedupe_key = ("EXISTENCE", "REL", "", lab, *props_tuple)
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)
                result.append(
                    {
                        "type": GraphConstraintType.EXISTENCE.value,
                        "node_type": "",
                        "property_name": properties[0],
                        "property_names": props_tuple,
                        "relationship_type": lab,
                    }
                )
            elif ctype == "RELATIONSHIP_KEY":
                dedupe_key = ("KEY", "REL", "", lab, *props_tuple)
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)
                result.append(
                    {
                        "type": GraphConstraintType.KEY.value,
                        "node_type": "",
                        "property_name": properties[0],
                        "property_names": props_tuple,
                        "relationship_type": lab,
                    }
                )
            elif ctype == "NODE_PROPERTY_UNIQUENESS":
                dedupe_key = ("UNIQUENESS", "NODE", lab, "", *props_tuple)
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)
                result.append(
                    {
                        "type": GraphConstraintType.UNIQUENESS.value,
                        "node_type": lab,
                        "property_name": properties[0],
                        "property_names": props_tuple,
                        "relationship_type": None,
                    }
                )
            elif ctype == "RELATIONSHIP_PROPERTY_UNIQUENESS":
                dedupe_key = ("UNIQUENESS", "REL", "", lab, *props_tuple)
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)
                result.append(
                    {
                        "type": GraphConstraintType.UNIQUENESS.value,
                        "node_type": "",
                        "property_name": properties[0],
                        "property_names": props_tuple,
                        "relationship_type": lab,
                    }
                )

        return result

    def _to_schema_entity_dict(
        self,
        key: str,
        property_dict: list[dict[str, Any]],
    ) -> dict[str, Any]:
        entity_dict: dict[str, Any] = {
            "label": key,
            "properties": [
                {
                    "name": p["property"],
                    "type": p["type"],
                }
                for p in property_dict
            ],
        }
        if self.additional_properties:
            entity_dict["additional_properties"] = self.additional_properties
        return entity_dict

    async def run(self, *args: Any, **kwargs: Any) -> GraphSchema:
        structured_schema = get_structured_schema(self.driver, database=self.database)
        graph_constraints = self._extract_graph_constraints_from_metadata(
            structured_schema
        )

        # node label with properties
        node_labels = set(structured_schema["node_props"].keys())
        node_types = [
            self._to_schema_entity_dict(key, properties)
            for key, properties in structured_schema["node_props"].items()
        ]

        # relationships with properties
        rel_labels = set(structured_schema["rel_props"].keys())
        relationship_types = [
            self._to_schema_entity_dict(key, properties)
            for key, properties in structured_schema["rel_props"].items()
        ]

        patterns = [
            (s["start"], s["type"], s["end"])
            for s in structured_schema["relationships"]
        ]

        # deal with nodes and relationships without properties
        for source, rel, target in patterns:
            if source not in node_labels:
                if self.additional_properties is False:
                    logger.warning(
                        f"SCHEMA: found node label {source} without property and additional_properties=False: this node label will always be pruned!"
                    )
                node_labels.add(source)
                node_types.append(
                    {
                        "label": source,
                    }
                )
            if target not in node_labels:
                if self.additional_properties is False:
                    logger.warning(
                        f"SCHEMA: found node label {target} without property and additional_properties=False: this node label will always be pruned!"
                    )
                node_labels.add(target)
                node_types.append(
                    {
                        "label": target,
                    }
                )
            if rel not in rel_labels:
                rel_labels.add(rel)
                relationship_types.append(
                    {
                        "label": rel,
                    }
                )
        schema_dict: dict[str, Any] = {
            "node_types": node_types,
            "relationship_types": relationship_types,
            "patterns": patterns,
            "constraints": graph_constraints,
        }
        if self.additional_node_types is not None:
            schema_dict["additional_node_types"] = self.additional_node_types
        if self.additional_relationship_types is not None:
            schema_dict["additional_relationship_types"] = (
                self.additional_relationship_types
            )
        if self.additional_patterns is not None:
            schema_dict["additional_patterns"] = self.additional_patterns
        return GraphSchema.model_validate(
            schema_dict,
        )
