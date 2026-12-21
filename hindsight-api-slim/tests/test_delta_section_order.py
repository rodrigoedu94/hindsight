"""Ordering of sections added and removed within one document delta."""

from hindsight_api.engine.reflect.delta_ops import AddSectionOp, RemoveSectionOp, apply_operations
from hindsight_api.engine.reflect.structured_doc import StructuredDocument, render_document, split_markdown


def _doc() -> StructuredDocument:
    return split_markdown("# Team Overview\n\n## Members\n\nA.\n\n## Cadence\n\nDaily.\n")


def test_add_section_child_stays_before_sibling_added_after_same_anchor():
    doc = _doc()
    outcome = apply_operations(
        doc,
        [
            AddSectionOp(heading="Tools", level=3, blocks=["x"], after_section_id="members"),
            AddSectionOp(heading="Budget", level=3, blocks=["z"], after_section_id="members"),
            AddSectionOp(heading="Tools Detail", level=4, blocks=["y"], after_section_id="Tools"),
        ],
    )
    assert outcome.skipped == []
    assert [s.id for s in outcome.document.sections] == [
        "team-overview",
        "members",
        "tools",
        "tools-detail",
        "budget",
        "cadence",
    ]
    rendered = render_document(outcome.document)
    assert rendered.index("### Tools") < rendered.index("#### Tools Detail") < rendered.index("### Budget")


def test_add_section_preserves_order_across_siblings_and_nested_children():
    doc = _doc()
    outcome = apply_operations(
        doc,
        [
            AddSectionOp(heading="Tools", level=3, blocks=["t"], after_section_id="members"),
            AddSectionOp(heading="Budget", level=3, blocks=["b"], after_section_id="members"),
            AddSectionOp(heading="Notes", level=3, blocks=["n"], after_section_id="members"),
            AddSectionOp(heading="Tools A", level=4, blocks=["ta"], after_section_id="Tools"),
            AddSectionOp(heading="Tools B", level=4, blocks=["tb"], after_section_id="Tools"),
            AddSectionOp(heading="Tools A1", level=5, blocks=["ta1"], after_section_id="Tools A"),
            AddSectionOp(heading="Tools C", level=4, blocks=["tc"], after_section_id="Tools"),
            AddSectionOp(heading="Budget A", level=4, blocks=["ba"], after_section_id="Budget"),
            AddSectionOp(heading="Roadmap", level=3, blocks=["r"], after_section_id="members"),
        ],
    )
    assert outcome.skipped == []
    assert [s.id for s in outcome.document.sections] == [
        "team-overview",
        "members",
        "tools",
        "tools-a",
        "tools-a1",
        "tools-b",
        "tools-c",
        "budget",
        "budget-a",
        "notes",
        "roadmap",
        "cadence",
    ]


def test_add_section_respects_resolved_anchor_without_skipping_unrelated_sections():
    doc = _doc()
    outcome = apply_operations(
        doc,
        [
            AddSectionOp(heading="Appendix", blocks=["end"]),
            AddSectionOp(heading="Alpha", blocks=["a"], after_section_id="members"),
            AddSectionOp(heading="Beta", blocks=["b"], after_section_id="Members"),
            AddSectionOp(heading="Alpha Detail", blocks=["ad"], after_section_id="Alpha"),
            AddSectionOp(heading="Tools", blocks=["t"], after_section_id="cadence"),
            AddSectionOp(heading="Budget", blocks=["z"], after_section_id="cadence"),
        ],
    )
    assert outcome.skipped == []
    assert [s.id for s in outcome.document.sections] == [
        "team-overview",
        "members",
        "alpha",
        "alpha-detail",
        "beta",
        "cadence",
        "tools",
        "budget",
        "appendix",
    ]


def test_removing_a_parent_preserves_the_position_of_surviving_children():
    outcome = apply_operations(
        _doc(),
        [
            AddSectionOp(heading="Tools", level=3, blocks=["x"], after_section_id="members"),
            AddSectionOp(heading="Budget", level=3, blocks=["z"], after_section_id="members"),
            AddSectionOp(heading="Detail", level=4, blocks=["y"], after_section_id="Tools"),
            RemoveSectionOp(section_id="tools"),
            AddSectionOp(heading="Notes", level=3, blocks=["n"], after_section_id="members"),
        ],
    )
    assert not outcome.skipped
    assert [s.id for s in outcome.document.sections][2:-1] == ["detail", "budget", "notes"]


def test_add_section_does_not_skip_section_readded_at_end_after_removal():
    doc = _doc()
    outcome = apply_operations(
        doc,
        [
            AddSectionOp(heading="Temp", blocks=["1"], after_section_id="cadence"),
            RemoveSectionOp(section_id="temp"),
            AddSectionOp(heading="Temp", blocks=["2"]),
            AddSectionOp(heading="After Cadence", blocks=["3"], after_section_id="cadence"),
        ],
    )
    assert outcome.skipped == []
    assert [s.id for s in outcome.document.sections] == [
        "team-overview",
        "members",
        "cadence",
        "after-cadence",
        "temp",
    ]
