"""tests/test_ast_scope_identity.py

Verifies scope-aware qualified identifier generation in Tree-Sitter AST extraction.
Guarantees:
1. Distinct function IDs for identical method names across different classes (__init__, invoke, etc.)
2. Scope qualification for nested classes and functions
3. Zero duplicate node IDs within extracted repository graphs
"""

import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

# Add graph-doc-gen-main to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from code_parser.extractor import Extractor


def test_scope_aware_method_identifiers():
    """Verify that identical method names in different classes produce distinct IDs."""
    code = """
class Context:
    def __init__(self, name):
        self.name = name

    def invoke(self):
        return self.name

class Command:
    def __init__(self, cmd):
        self.cmd = cmd

    def invoke(self):
        return self.cmd

def invoke():
    return "standalone"
"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        test_file = Path(tmp_dir) / "sample.py"
        test_file.write_text(code, encoding="utf-8")

        ext = Extractor(repo_id="test_repo")
        ext.parse_directory(tmp_dir)
        graph = ext.get_graph()

        nodes = graph["nodes"]
        node_ids = [n["properties"]["id"] for n in nodes]

        # 1. Total nodes must have 0 duplicate IDs
        counts = Counter(node_ids)
        duplicates = {k: v for k, v in counts.items() if v > 1}
        assert len(duplicates) == 0, f"Found duplicate IDs: {duplicates}"

        # 2. Check specific qualified IDs
        expected_context_init = "repo:test_repo:function:sample.py::Context::__init__"
        expected_command_init = "repo:test_repo:function:sample.py::Command::__init__"
        expected_context_invoke = "repo:test_repo:function:sample.py::Context::invoke"
        expected_command_invoke = "repo:test_repo:function:sample.py::Command::invoke"
        expected_standalone_invoke = "repo:test_repo:function:sample.py::invoke"

        assert expected_context_init in node_ids
        assert expected_command_init in node_ids
        assert expected_context_invoke in node_ids
        assert expected_command_invoke in node_ids
        assert expected_standalone_invoke in node_ids


def test_nested_class_and_function_qualification():
    """Verify that nested classes and closures receive hierarchical scope qualifiers."""
    code = """
class Outer:
    class Inner:
        def process(self):
            pass

def outer_func():
    def inner_helper():
        pass
"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        test_file = Path(tmp_dir) / "nested.py"
        test_file.write_text(code, encoding="utf-8")

        ext = Extractor(repo_id="nested_repo")
        ext.parse_directory(tmp_dir)
        graph = ext.get_graph()

        node_ids = {n["properties"]["id"] for n in graph["nodes"]}

        assert "repo:nested_repo:class:nested.py::Outer" in node_ids
        assert "repo:nested_repo:class:nested.py::Outer::Inner" in node_ids
        assert "repo:nested_repo:function:nested.py::Outer::Inner::process" in node_ids
        assert "repo:nested_repo:function:nested.py::outer_func" in node_ids
        assert "repo:nested_repo:function:nested.py::outer_func::inner_helper" in node_ids


def test_overload_collision_resolution():
    """Verify that multiple definitions of the same function name in the same scope produce unique IDs."""
    code = """
def command(name: str):
    pass

def command(name: int):
    pass
"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        test_file = Path(tmp_dir) / "overloads.py"
        test_file.write_text(code, encoding="utf-8")

        ext = Extractor(repo_id="overload_repo")
        ext.parse_directory(tmp_dir)
        graph = ext.get_graph()

        node_ids = [n["properties"]["id"] for n in graph["nodes"]]
        counts = Counter(node_ids)
        assert len(node_ids) == len(counts), "Overloaded function produced colliding IDs"
        assert "repo:overload_repo:function:overloads.py::command" in node_ids
        assert "repo:overload_repo:function:overloads.py::command#1" in node_ids
