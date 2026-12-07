"""Smoke tests for `Tree.draw_text` / `Tree.draw_svg`: both the tskit
delegation path (on `TskitLocalTree`) and the generic ASCII fallback (on a
hand-built `_ManualTree`).

The exact string output is not pinned (brittle). The tests check that the
renderer runs, includes the expected sample/allele tokens, and raises in the
documented case.
"""
from __future__ import annotations

import numpy as np
import pytest

from ancestree import Posterior, STATES
from ancestree.focal import FocalNode
from ancestree.plotting import FocalTreePlot
from ancestree.sites import Site
from ancestree.trees import OutgroupLadderTree, TskitLocalTree
from tests._helpers import panel_site, panel_ts


def _polytomy_tree():
    from tests.test_likelihood import _polytomy_tree as p
    return p()


def _ladder() -> OutgroupLadderTree:
    """Six ingroup haplotypes below three outgroups, ``K0..K4`` set explicitly."""
    ladder = OutgroupLadderTree([f"i{k}" for k in range(6)], ["o1", "o2", "o3"])
    ladder.set_params([0.004, 0.008, 0.006, 0.014, 0.020])
    return ladder


def test_tskit_draw_text_runs(small_ts):
    tree = TskitLocalTree(small_ts, position=0.0)
    out = tree.draw_text()
    assert isinstance(out, str) and len(out) > 0


def test_tskit_draw_text_with_site_inlines_alleles(small_ts):
    tree = TskitLocalTree(small_ts, position=0.0)
    samples = [str(int(s)) for s in small_ts.samples()]
    site = Site(
        chrom="1", pos=1, alleles=("A", "C"),
        tip_alleles={s: ("A" if i % 2 == 0 else "C") for i, s in enumerate(samples)},
    )
    out = tree.draw_text(site=site)
    for s in samples:
        assert f"{s}=" in out


def test_tskit_draw_text_with_posterior_shows_map(small_ts):
    tree = TskitLocalTree(small_ts, position=0.0)
    posterior = Posterior(alleles=STATES, values=np.array([0.7, 0.2, 0.05, 0.05]))
    out = tree.draw_text(posterior=posterior)
    assert "MAP=A" in out
    assert "0.700" in out


def test_generic_draw_text_runs():
    """Default ASCII renderer used by Tree subclasses that do not override
    (NexusTree / OutgroupLadderTree once they exist)."""
    tree = _polytomy_tree()
    out = tree.draw_text()
    assert isinstance(out, str)
    for n in ("0", "1", "2"):
        assert n in out


def test_generic_draw_text_with_site_inlines_alleles():
    tree = _polytomy_tree()
    site = Site(
        chrom="1", pos=1, alleles=("A", "C", "G"),
        tip_alleles={"A": "A", "B": "C", "C": "G"},
    )
    out = tree.draw_text(site=site)
    assert "A=A" in out
    assert "B=C" in out
    assert "C=G" in out


def test_tskit_draw_svg_runs(small_ts):
    tree = TskitLocalTree(small_ts, position=0.0)
    out = tree.draw_svg()
    assert "<svg" in out


def test_generic_draw_svg_runs_on_a_non_tskit_backend():
    """Every Tree renders through tskit, not only the tskit-backed one."""
    out = _polytomy_tree().draw_svg()
    assert "<svg" in out


def test_generic_draw_svg_marks_the_focal_position():
    """A focal part-way along a branch is drawn on that branch."""
    from ancestree._viz import FOCAL_COLOUR, TreeRenderer

    tree = _polytomy_tree()
    on_node = TreeRenderer.draw_svg(tree, focal_at=(tree.root, 0.0))
    assert FOCAL_COLOUR in on_node
    kid = next(iter(tree.children(tree.root)))
    mid = TreeRenderer.draw_svg(
        tree, focal_at=(kid, 0.5 * tree.branch_length(kid)))
    # The spliced point is an extra node, so the mid-branch mark carries one
    # more node than the on-node one.
    assert mid.count("class=\"") > on_node.count("class=\"")


@pytest.mark.parametrize("ingroup, fraction, want", [
    (["a", "b"], 0.5, 0.5), (["c", "d"], 0.5, 0.5), (["a"], 0.75, 0.5)])
def test_svg_and_matplotlib_mark_the_same_fraction_of_a_branch(
        ingroup, fraction, want):
    """Regression: on a non-ultrametric tree the SVG spliced the marker at
    ``tau`` above the node in drawn heights, which stretch branches to the
    deepest tip, so it sat at 0.125 of the branch where draw() showed 0.5."""
    from ancestree._viz import TreeRenderer
    from ancestree.trees import FixedTree

    tree = FixedTree.from_newick("((a:1,b:2):1,(c:0.5,d:3):2,e:6);")
    plot = FocalTreePlot(tree, FocalNode("ingroup_mrca", fraction=fraction),
                         ingroup_samples=ingroup)
    node, tau = plot._resolve()
    ts_tree, _, focal = TreeRenderer._as_tskit_tree(plot.canvas,
                                                    focal_at=(node, tau))
    below = ts_tree.time(ts_tree.children(focal)[0])
    svg = ((ts_tree.time(focal) - below)
           / (ts_tree.time(ts_tree.parent(focal)) - below))
    y = plot._position[node][1]
    drawn = ((plot._focal_point()[1] - y)
             / (plot._position[plot._parent[node]][1] - y))
    assert svg == pytest.approx(want)
    assert drawn == pytest.approx(want)


class TestRendererLabels:
    def test_a_tip_the_site_did_not_observe_is_marked_unknown(self):
        ts, ids = panel_ts()
        tree = TskitLocalTree(ts, position=0.0)
        site = panel_site(ids)
        del site.tip_alleles[str(ids["b"])]
        out = tree.draw_text(site=site)
        assert f"{ids['b']}=?" in out
        assert f"{ids['a']}=A" in out

    def test_svg_labels_are_xml_escaped(self):
        """Names holding ``&`` or ``<`` render as well-formed XML. They were
        inserted raw, so the SVG did not parse."""
        import xml.dom.minidom

        from ancestree._viz import TreeRenderer
        from ancestree.trees import FixedTree

        tree = FixedTree.from_newick("((a&b:0.1,c<d:0.1):0.1,e:0.2);")
        svg = TreeRenderer.draw_svg(tree, focal_at=(tree.root, 0.0),
                                    focal_label="f<1>")
        xml.dom.minidom.parseString(svg)
        for text in ("a&amp;b", "c&lt;d", "f&lt;1&gt;"):
            assert text in svg
        assert TreeRenderer._svg_name("x<_1&2").startswith("x&lt;<tspan")
        assert TreeRenderer._svg_name("x<_1&2").endswith(">1&amp;2</tspan>")

    def test_tskit_backend_svg_labels_are_xml_escaped(self):
        import xml.dom.minidom

        ts, ids = panel_ts()
        tree = TskitLocalTree(ts, position=0.0, sample_map={"a&<b": ids["a"]})
        svg = tree.draw_svg()
        xml.dom.minidom.parseString(svg)
        assert "a&amp;&lt;b" in svg

    def test_the_svg_root_carries_the_map_state(self):
        posterior = Posterior(alleles=STATES,
                              values=np.array([0.7, 0.2, 0.05, 0.05]))
        svg = _ladder().draw_svg(posterior=posterior)
        assert "MAP=A 0.7000" in svg


class TestFocalTreePlotAnchors:
    """Where the focal marker lands on a genealogy drawn as a canvas."""

    def test_the_ingroup_mrca_anchor_needs_an_ingroup(self):
        ts, _ = panel_ts()
        plot = FocalTreePlot(TskitLocalTree(ts, position=0.0))
        with pytest.raises(ValueError, match="ingroup_samples="):
            plot._focal_point()

    @pytest.mark.parametrize("ingroup", [("a", "b", "c", "d"), ("a", "c")])
    def test_the_anchor_is_the_mrca_of_the_ingroup_tips(self, ingroup):
        ts, ids = panel_ts()
        plot = FocalTreePlot(TskitLocalTree(ts, position=0.0),
                             ingroup_samples=[str(ids[s]) for s in ingroup])
        # The canvas is six units tall, so a node at time 3 sits at y = 3.
        assert plot._focal_point()[1] == pytest.approx(3.0)

    @pytest.mark.parametrize("focal", [
        "ingroup_mrca",
        FocalNode("ingroup_mrca", fraction=0.5),
        FocalNode("ingroup_mrca", coalescences=1),
        FocalNode("ingroup_mrca", depth=0.5),
    ])
    def test_a_single_ingroup_tip_is_placed_where_the_library_reads(self, focal):
        """Regression: the plot anchored a one-sample ingroup on the tip's
        parent, while :meth:`FocalNode._locate` reads at the tip itself, so
        every placement measured from the anchor was drawn one branch high."""
        ts, ids = panel_ts()
        plot = FocalTreePlot(TskitLocalTree(ts, position=0.0), focal,
                             ingroup_samples=[str(ids["a"])])
        read = FocalNode.parse(focal)._locate(ts.first(), [ids["a"]])
        node, tau = plot._resolve()
        assert (int(node), tau) == (read.node, pytest.approx(read.tau))

    def test_a_fraction_above_a_root_anchor_stays_on_the_root(self):
        ts, ids = panel_ts()
        everyone = [str(ids[s]) for s in ("a", "b", "c", "d", "o1", "o2")]
        plot = FocalTreePlot(TskitLocalTree(ts, position=0.0),
                             FocalNode("ingroup_mrca", fraction=0.5),
                             ingroup_samples=everyone)
        root = FocalTreePlot(TskitLocalTree(ts, position=0.0), "panel_root")
        assert plot._focal_point() == pytest.approx(root._focal_point())
        assert plot._focal_point()[1] == pytest.approx(6.0)

    def test_a_depth_on_a_genealogy_is_measured_from_the_sample_plane(self):
        ts, ids = panel_ts()
        plot = FocalTreePlot(TskitLocalTree(ts, position=0.0),
                             FocalNode("ingroup_mrca", depth=4.5),
                             ingroup_samples=[str(ids[s]) for s in "abcd"])
        # Half-way up the branch from the ingroup MRCA (time 3) to the root
        # (time 6).
        assert plot._focal_point()[1] == pytest.approx(4.5)

    def test_one_coalescence_lands_on_the_first_join_of_a_ladder(self):
        ladder = _ladder()
        by_join = FocalTreePlot(ladder, FocalNode("ingroup_mrca", coalescences=1))
        # K0 is the branch from the ingroup MRCA to the first join, so a
        # depth of exactly K0 names the same node.
        by_depth = FocalTreePlot(ladder, FocalNode("ingroup_mrca", depth=0.004))
        below = FocalTreePlot(ladder)._focal_point()[1]
        above = FocalTreePlot(ladder, "panel_root")._focal_point()[1]
        assert by_join._focal_point() == pytest.approx(by_depth._focal_point())
        assert below < by_join._focal_point()[1] < above

    def test_one_coalescence_skips_a_unary_node(self):
        """Regression: the marker for ``coalescences=1`` sat on a unary node
        above the ingroup MRCA, not on the first join the inference reads at."""
        from tests.test_focal import UNARY_TS_JOIN, _unary_ts

        ts = _unary_ts()
        plot = FocalTreePlot(TskitLocalTree(ts, position=0.5),
                             FocalNode("ingroup_mrca", coalescences=1),
                             ingroup_samples=["0", "1"])
        assert plot._focal_point()[1] == pytest.approx(
            ts.node(UNARY_TS_JOIN).time)
