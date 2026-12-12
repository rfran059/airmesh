"""The output tree: mesh/fluent split, labelled sweep folders, back-compat."""

from pathlib import Path

import pytest

from airmesh import output


def test_sweep_label_is_obvious_and_safe():
    label = output.sweep_label("stack_aoa", 0.0, 10.0, 2.5)
    assert label == "sweep_stack_aoa_0_to_10_step2p5"
    assert not set(label) & set('/\\:*?"<>| ')
    assert output.sweep_label("stack_aoa", -2.5, 12.0, 1.5) == \
        "sweep_stack_aoa_m2p5_to_12_step1p5"


def test_labels_cannot_escape_the_root(tmp_path):
    label = output.sweep_label("../../etc", -1.0, 1.0, .5)
    mesh, fluent = output.sweep_dirs(tmp_path, "../../etc", -1.0, 1.0, .5)
    root = tmp_path.resolve()
    assert mesh.is_relative_to(root) and fluent.is_relative_to(root)
    assert ".." not in label and "/" not in label and "\\" not in label
    with pytest.raises(ValueError):
        output.layout(tmp_path, "nonsense")


def test_both_kinds_are_created_and_named(tmp_path):
    mesh, fluent = output.sweep_dirs(tmp_path, "stack_aoa", 0.0, 5.0, 2.5)
    assert mesh.is_dir() and fluent.is_dir()
    assert mesh.parent.name == "mesh" and fluent.parent.name == "fluent"
    assert mesh.name == fluent.name == "sweep_stack_aoa_0_to_5_step2p5"


def test_the_same_sweep_lands_in_the_same_folder(tmp_path):
    a, b = output.sweep_dirs(tmp_path, "stack_aoa", 0.0, 5.0, 2.5)
    c, d = output.sweep_dirs(tmp_path, "stack_aoa", 0.0, 5.0, 2.5)
    assert (a, b) == (c, d)


def test_plan_defaults_to_the_legacy_flat_folder(tmp_path):
    plan = output.resolve({"output": {"dir": str(tmp_path), "base_name": "case"}})
    assert plan.mesh_dir == tmp_path.resolve()
    assert plan.fluent_dir == tmp_path.resolve()
    assert plan.msh == tmp_path.resolve() / "case.msh"
    assert not plan.want_fluent


def test_plan_standard_layout_splits_mesh_and_fluent(tmp_path):
    plan = output.resolve({"output": {"dir": str(tmp_path), "base_name": "case",
                                      "layout": "standard", "fluent": True}})
    assert plan.mesh_dir == (tmp_path.resolve() / "mesh")
    assert plan.fluent_dir == (tmp_path.resolve() / "fluent")
    assert plan.msh == tmp_path.resolve() / "mesh" / "case.msh"
    assert plan.fluent_msh == tmp_path.resolve() / "fluent" / "case_fluent.msh"
    assert plan.want_fluent


def test_plan_honours_explicit_sweep_dirs(tmp_path):
    mesh, fluent = output.sweep_dirs(tmp_path, "stack_aoa", 0.0, 5.0, 2.5)
    plan = output.resolve({"output": {"mesh_dir": str(mesh), "fluent_dir": str(fluent),
                                      "base_name": "case1", "fluent": True}})
    assert plan.mesh_dir == mesh.resolve()
    assert plan.fluent_dir == fluent.resolve()
    assert plan.fluent_msh.name == "case1_fluent.msh"


def test_case_name_matches_the_existing_style():
    assert output.case_name("BE122", 0, "stack_aoa", 2.5) == "BE122_case01_stack_aoa_2p5"
    assert output.case_name("BE122", 11, "aoa", -1.0) == "BE122_case12_aoa_m1"
    assert output.case_name("BE 122/x", 0, "a", 0.0) == "BE_122_x_case01_a_0"
