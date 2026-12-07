"""Tests for OutgroupLadderTree.from_newick, FixedTreeInference(fit_required=False) and a species tree used as given."""
from __future__ import annotations

import sys

import numpy as np
import pytest
import ancestree as anc

from ancestree import (
    FixedTreeInference,
    JC69,
    OutgroupLadderTree,
    Site,
    TskitLocalTree,
)

from tests._helpers import no_counts as _no_counts


class TestFromNewickTopology:
    """Topology + ordering extraction from a typical species-tree Newick."""

    def test_three_outgroups(self):
        nwk = "((((tsk_0,tsk_1,tsk_2):0.05,O_1:0.10):0.08,O_2:0.20):0.15,O_3:0.40);"
        tree = OutgroupLadderTree.from_newick(
            nwk, ingroup_samples=["tsk_0", "tsk_1", "tsk_2"],
            outgroup_samples=["O_1", "O_2", "O_3"],
        )
        assert tree.outgroup_samples == ("O_1", "O_2", "O_3")
        assert tree.n_outgroups == 3
        # External params map 1-to-1 to all 2n-1=5 internal ladder branches:
        #   K_0 = 0.05 (I → n_1)
        #   K_1 = 0.10 (n_1 → O_1)
        #   K_2 = 0.08 (n_1 → n_2)
        #   K_3 = 0.20 (n_2 → O_2)
        #   K_4 = 0.15 + 0.40 = 0.55 (folded degree-2 Newick root → O_3)
        np.testing.assert_allclose(tree.param_vector, [0.05, 0.10, 0.08, 0.20, 0.55])

    def test_two_outgroups(self):
        nwk = "(((tsk_0,tsk_1):0.05,O_1:0.10):0.08,O_2:0.30);"
        tree = OutgroupLadderTree.from_newick(
            nwk, ingroup_samples=["tsk_0", "tsk_1"],
            outgroup_samples=["O_1", "O_2"],
        )
        assert tree.outgroup_samples == ("O_1", "O_2")
        # External params for n=2 (EST-SFS-style 2n-1): (K0, K1, K2) map 1-to-1
        # to K^int_0 (= I → n_1 = 0.05), K^int_1 (= n_1 → O_1 = 0.10), and
        # K^int_2 (= the degree-2 folded n_1 → O_2 backbone = 0.08+0.30 = 0.38).
        np.testing.assert_allclose(tree.param_vector, [0.05, 0.10, 0.38])

    def test_one_outgroup(self):
        nwk = "((tsk_0,tsk_1):0.05,O_1:0.20);"
        tree = OutgroupLadderTree.from_newick(
            nwk, ingroup_samples=["tsk_0", "tsk_1"], outgroup_samples=["O_1"],
        )
        assert tree.outgroup_samples == ("O_1",)
        # K_0 = 0.05 + 0.20 (both edges at the Newick root)
        np.testing.assert_allclose(tree.param_vector, [0.25])

    def test_single_ingroup_sample(self):
        nwk = "((tsk_0:0.05,O_1:0.10):0.08,O_2:0.30);"
        tree = OutgroupLadderTree.from_newick(
            nwk, ingroup_samples=["tsk_0"], outgroup_samples=["O_1", "O_2"],
        )
        assert tree.outgroup_samples == ("O_1", "O_2")

    def test_outgroup_divergences_from_full_ladder(self):
        """Every ``K^int_0..K^int_{2n-2}`` is exposed individually (no pinning);
        ``outgroup_divergence()`` sums the appropriate ladder edges.
        """
        nwk = "((((tsk_0,tsk_1):0.05,O_1:0.10):0.08,O_2:0.20):0.15,O_3:0.40);"
        tree = OutgroupLadderTree.from_newick(
            nwk, ingroup_samples=["tsk_0", "tsk_1"],
            outgroup_samples=["O_1", "O_2", "O_3"],
        )
        # K_i extracted above: K_0=0.05, K_1=0.10, K_2=0.08, K_3=0.20, K_4=0.55.
        expected = np.array([
            0.05 + 0.10,  # I → O_1 = K_0 + K_1
            0.05 + 0.08 + 0.20,  # I → O_2 = K_0 + K_2 + K_3
            0.05 + 0.08 + 0.55,  # I → O_3 = K_0 + K_2 + K_4
        ])
        np.testing.assert_allclose(tree.outgroup_divergence(), expected)

    def test_prunes_extra_leaves(self):
        """Newick may contain leaves not listed as ingroup or outgroup, they
        get pruned out, and degree-2 internals are collapsed with branch-
        length summation."""
        # Newick has 4 outgroups but only 2 are listed. The others (O_2, O_3) are pruned.
        nwk = "((((tsk_0,tsk_1):0.05,O_1:0.10):0.08,O_2:0.20):0.15,O_3:0.40);"
        tree = OutgroupLadderTree.from_newick(
            nwk, ingroup_samples=["tsk_0", "tsk_1"],
            outgroup_samples=["O_1"],
        )
        assert tree.outgroup_samples == ("O_1",)


class TestFromNewickErrors:
    def test_missing_ingroup_sample(self):
        nwk = "(((A,B):0.1,O_1:0.2):0.3,O_2:0.4);"
        with pytest.raises(ValueError, match="not found"):
            OutgroupLadderTree.from_newick(
                nwk, ingroup_samples=["A", "B", "ZZZ"],
                outgroup_samples=["O_1", "O_2"],
            )

    def test_missing_outgroup_sample(self):
        nwk = "(((A,B):0.1,O_1:0.2):0.3,O_2:0.4);"
        with pytest.raises(ValueError, match="not found"):
            OutgroupLadderTree.from_newick(
                nwk, ingroup_samples=["A", "B"],
                outgroup_samples=["O_1", "ZZZ"],
            )

    def test_overlap_between_ingroup_outgroup(self):
        nwk = "((A,B):0.1,O_1:0.2);"
        with pytest.raises(ValueError, match="appear in both"):
            OutgroupLadderTree.from_newick(
                nwk, ingroup_samples=["A", "B"], outgroup_samples=["A"],
            )

    def test_empty_outgroup_rejected(self):
        nwk = "(tsk_0,tsk_1);"
        with pytest.raises(ValueError, match="must be non-empty"):
            OutgroupLadderTree.from_newick(
                nwk, ingroup_samples=["tsk_0", "tsk_1"], outgroup_samples=[],
            )

    def test_paraphyletic_ingroup_rejected(self):
        """Ingroup samples cannot be split across non-sister clades."""
        nwk = "(((tsk_0:0.1,O_1:0.1):0.1,(tsk_1:0.1,O_2:0.1):0.1):0.1,O_3:0.5);"
        with pytest.raises(ValueError, match="non-ingroup leaves found"):
            OutgroupLadderTree.from_newick(
                nwk, ingroup_samples=["tsk_0", "tsk_1"],
                outgroup_samples=["O_1", "O_2", "O_3"],
            )

    def test_a_zero_length_newick_raises(self):
        """A Newick whose ladder branches are all zero is rejected.

        A non-positive ladder branch means no divergence, which is never a
        usable tree. Callers who want the rates fitted should omit the Newick
        and build the ladder from the sample names instead.
        """
        with pytest.raises(ValueError, match="must be dated"):
            OutgroupLadderTree.from_newick(
                "(((tsk_0:0,tsk_1:0):0,O_1:0):0,O_2:0);",
                ingroup_samples=["tsk_0", "tsk_1"],
                outgroup_samples=["O_1", "O_2"],
            )

    @pytest.mark.parametrize("newick, edge", [
        ("((a:.1,b:.1):.1,c);", "'c'"),
        ("((a:.1,b:.1),c:.2);", "the ancestor of a, b"),
        ("(((a:.1,b:.1):.1,c:.2),d:.3);", "the ancestor of a, b, c"),
        ("(((a:.1,b:.1):.1,(c:.2,x)):.2,d:.3);", "the ancestor of c"),
    ])
    def test_an_edge_without_a_length_raises_naming_it(self, newick, edge):
        """Regression: an absent branch length on a ladder edge was read as 0,
        so ``((a:.1,b:.1):.1,c);`` was accepted with ``c`` at the root and
        an edge summed into a ladder branch was silently shortened."""
        outgroups = ["c", "d"] if "d:" in newick else ["c"]
        with pytest.raises(ValueError,
                           match=f"the edge into {edge} has no branch length"):
            OutgroupLadderTree.from_newick(newick, ["a", "b"], outgroups)

    def test_edges_the_ladder_does_not_read_need_no_length(self):
        """Edges within the ingroup clade and into pruned leaves are unused."""
        tree = OutgroupLadderTree.from_newick(
            "(((a,b):.1,(c:.2,x):.05):.3,(d:.4,y):.1);", ["a", "b"], ["c", "d"])
        np.testing.assert_allclose(tree.param_vector, [0.1, 0.25, 0.8])

    def test_an_edge_above_the_kept_leaves_needs_no_length(self):
        """Regression: pruning ``x`` folds the unlengthed edge above the kept
        leaves into the root, yet it was rejected as a missing ladder length."""
        tree = OutgroupLadderTree.from_newick(
            "((((a:.1,b:.1):.2,c:.3):.4,d:.7),x:1);", ["a", "b"], ["c", "d"])
        np.testing.assert_allclose(tree.param_vector, [0.2, 0.3, 1.1])

    def test_more_than_one_tree(self):
        with pytest.raises(ValueError, match="exactly one tree"):
            OutgroupLadderTree.from_newick("(a:1,b:1):0;(c:1,d:1):0;", ["a"], ["b"])

    def test_samples_missing_from_newick(self):
        with pytest.raises(ValueError, match="not found as"):
            OutgroupLadderTree.from_newick("(a:1,b:1):0;", ["x"], ["y"])


class TestNewickLeafNames:
    """Regression: leaf names were keyed as written, so a duplicated name
    merged two tips into one sample (the other an unnamed, always-marginalised
    tip), an empty name became the key ``None``, and a quoted name kept its
    quotes and matched no sample."""

    @pytest.mark.parametrize("nwk, match", [
        ("(a:1,a:1,b:2);", "'a' appears more than once"),
        ("(a:1,:1,b:2);", "every leaf needs a name"),
    ])
    def test_a_fixed_tree_refuses_a_duplicated_or_empty_name(self, nwk, match):
        with pytest.raises(ValueError, match=match):
            TskitLocalTree.from_newick(nwk)

    def test_a_fixed_tree_unquotes_its_names(self):
        tree = TskitLocalTree.from_newick("('a b':1,'x''y':1,c:2);")
        assert all(tree.tip_for_sample(s) is not None
                   for s in ("a b", "x'y", "c"))

    def test_a_ladder_refuses_a_duplicated_name(self):
        with pytest.raises(ValueError, match="'a' appears more than once"):
            OutgroupLadderTree.from_newick("((a:1,a:1):1,o:2);", ["a"], ["o"])

    def test_a_ladder_unquotes_its_names(self):
        tree = OutgroupLadderTree.from_newick(
            "(('a b':1,c:1):1,'o':2);", ["a b", "c"], ["o"])
        assert tree.outgroup_samples == ("o",)
        assert tree.ingroup_samples == ("a b", "c")


class TestFromNewickLadderViolations:
    """Topologies that are not an outgroup ladder are refused by name."""

    def test_two_siblings_at_one_step(self):
        nwk = "((i0:0.1,i1:0.1):0.2,o1:0.3,o2:0.4);"
        with pytest.raises(ValueError, match="expected exactly 1 sibling"):
            OutgroupLadderTree.from_newick(nwk, ["i0", "i1"], ["o1", "o2"])

    def test_outgroups_grouped_as_a_clade(self):
        nwk = "((i0:0.1,i1:0.1):0.2,(o1:0.1,o2:0.1):0.2);"
        with pytest.raises(ValueError, match="must be a leaf"):
            OutgroupLadderTree.from_newick(nwk, ["i0", "i1"], ["o1", "o2"])


class TestNewickImportGuard:
    """Both Newick constructors name the missing package in their error."""

    @pytest.fixture
    def without_newick(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "newick", None)

    def test_local_tree(self, without_newick):
        with pytest.raises(ImportError, match="pip install newick"):
            TskitLocalTree.from_newick("(a:1,b:1);")

    def test_ladder(self, without_newick):
        with pytest.raises(ImportError, match="pip install newick"):
            OutgroupLadderTree.from_newick(
                "((i0:1,i1:1):1,o1:1);", ["i0", "i1"], ["o1"],
            )


class TestNonMonophyleticIngroupRejected:
    """The MRCA-subtree check is the sole guard against a split ingroup."""

    @staticmethod
    def _build(newick: str):
        return anc.OutgroupLadderTree.from_newick(
            newick, ingroup_samples=["i1", "i2"], outgroup_samples=["o1", "o2"],
        )

    @pytest.mark.parametrize("newick", [
        "((i1:1,(o1:0.5,i2:0.5):0.5):1,o2:2);",  # outgroup nested in the ingroup
        "((i1:1,o1:1):1,(i2:1,o2:1):1);",  # ingroup split by an outgroup
    ])
    def test_non_monophyletic_ingroup_raises(self, newick):
        with pytest.raises(ValueError, match="monophyletic"):
            self._build(newick)

    def test_well_formed_ladder_still_builds(self):
        assert self._build("(((i1:1,i2:1):1,o1:2):1,o2:3);").n_outgroups == 2


class TestFitRequiredFalse:
    """FixedTreeInference(fit_required=False) skips MLE; uses tree's branch rates."""

    def test_infer_without_fit_works(self):
        nwk = "(((tsk_0,tsk_1,tsk_2):0.05,O_1:0.10):0.08,O_2:0.30);"
        tree = OutgroupLadderTree.from_newick(
            nwk, ingroup_samples=["tsk_0", "tsk_1", "tsk_2"],
            outgroup_samples=["O_1", "O_2"],
        )
        site = Site(
            chrom="1", pos=1, alleles=("A", "C"),
            tip_alleles={"O_1": "A", "O_2": "A"},
        )
        inf = FixedTreeInference(
            [site], JC69(), _no_counts(), tree=tree,
            fit_required=False,
        )
        # No .fit(), should run.
        results = list(inf.infer())
        assert len(results) == 1
        _, post = results[0]
        # Two outgroups both A → MAP should be A.
        assert post.map_allele == "A"
        assert post.max_prob > 0.5

    def test_default_still_requires_fit(self):
        """The default fit_required=True keeps the existing RuntimeError contract."""
        nwk = "(((tsk_0,tsk_1):0.05,O_1:0.10):0.08,O_2:0.30);"
        tree = OutgroupLadderTree.from_newick(
            nwk, ingroup_samples=["tsk_0", "tsk_1"],
            outgroup_samples=["O_1", "O_2"],
        )
        site = Site(
            chrom="1", pos=1, alleles=("A", "C"),
            tip_alleles={"O_1": "A", "O_2": "C"},
        )
        inf = FixedTreeInference(
            [site], JC69(), _no_counts(), tree=tree,
            n_target_sites=1,
        )
        with pytest.raises(RuntimeError, match="called before fit"):
            list(inf.infer())

    def test_newick_branch_rates_are_used_verbatim(self):
        """Posterior with fit_required=False matches a direct kernel call at the same rates."""
        nwk = "(((tsk_0,tsk_1):0.05,O_1:0.10):0.08,O_2:0.30);"
        tree = OutgroupLadderTree.from_newick(
            nwk, ingroup_samples=["tsk_0", "tsk_1"],
            outgroup_samples=["O_1", "O_2"],
        )
        site = Site(
            chrom="1", pos=1, alleles=("A", "C"),
            tip_alleles={"O_1": "A", "O_2": "C"},
        )
        inf = FixedTreeInference(
            [site], JC69(), _no_counts(), tree=tree,
            fit_required=False,
        )
        _, post = next(iter(inf.infer()))

        # Compare against hand-running the Likelihood engine on the same tree.
        from ancestree.likelihood import Likelihood
        from scipy.special import logsumexp
        log_L = Likelihood(JC69()).log_likelihoods(tree, [site])[0]
        log_prior = np.full(4, -np.log(4))
        log_post = log_L + log_prior
        log_post -= logsumexp(log_post)
        expected = np.exp(log_post)
        np.testing.assert_allclose(post.values, expected, atol=1e-10)


class TestSpeciesTreeAsGiven:
    """A dated tree that is not a ladder: every leaf a tip, nothing fitted,
    and the sample names only set the reporting node."""

    #: Not ultrametric, with two sister species below a deeper third.
    NEWICK = "((h:0.01,(c:0.02,b:0.02):0.03):0.02,g:0.07);"
    SITE = Site(
        chrom="1", pos=1, alleles=("A", "C"),
        tip_alleles={"h": "A", "c": "A", "b": "C", "g": "A"},
    )

    @staticmethod
    def _jc69(t: float) -> np.ndarray:
        """JC69 transition matrix over ``t`` expected substitutions per site."""
        decay = np.exp(-4.0 * t / 3.0)
        return decay * np.eye(4) + (1.0 - decay) / 4.0

    def _posterior(self, **kwargs) -> np.ndarray:
        inf = FixedTreeInference(
            [self.SITE], JC69(), tree=anc.FixedTree.from_newick(self.NEWICK),
            progress=False, **kwargs)
        assert inf.fit() == {}
        return next(iter(inf.infer()))[1].values

    def test_branch_lengths_are_kept(self):
        tree = TskitLocalTree.from_newick(self.NEWICK)
        for name, length in {"h": 0.01, "c": 0.02, "b": 0.02, "g": 0.07}.items():
            assert tree.branch_length(tree.tip_for_sample(name)) == pytest.approx(length)

    def test_time_scale_rescales_the_branches(self):
        """A tree dated in other units with its rate gives the posterior of
        the same tree written in substitutions per site."""
        scaled = "((h:1e6,(c:2e6,b:2e6):3e6):2e6,g:7e6);"
        inf = FixedTreeInference(
            [self.SITE], JC69(), progress=False,
            tree=anc.FixedTree.from_newick(scaled, time_scale=1e-8))
        np.testing.assert_allclose(
            next(iter(inf.infer()))[1].values, self._posterior(), rtol=1e-10)

    def test_posterior_matches_pruning_by_hand(self):
        """The posterior at the root, and at the ancestor the labels name,
        equals the pruning recursion written out under a uniform prior."""
        P = self._jc69
        a_tip, c_tip = np.eye(4)[0], np.eye(4)[1]
        sisters = (P(0.02) @ a_tip) * (P(0.02) @ c_tip)
        upper = (P(0.01) @ a_tip) * (P(0.03) @ sisters)
        at_root = (P(0.02) @ upper) * (P(0.07) @ a_tip)
        # Read at the ancestor of c and b, the rest of the tree hangs above it.
        above = (P(0.01) @ a_tip) * (P(0.02) @ (P(0.07) @ a_tip))
        at_sisters = sisters * (P(0.03) @ above)

        np.testing.assert_allclose(
            self._posterior(), at_root / at_root.sum(), rtol=1e-10)
        np.testing.assert_allclose(
            self._posterior(ingroup_samples=["c", "b"]),
            at_sisters / at_sisters.sum(), rtol=1e-10)

    def test_labels_do_not_change_the_likelihood(self):
        """Naming an ingroup moves the reporting node and nothing else: read
        back at the root, the posterior is the unlabelled one."""
        np.testing.assert_allclose(
            self._posterior(ingroup_samples=["c", "b"], focal="panel_root"),
            self._posterior(), rtol=1e-12)

    def test_outgroups_alone_set_the_ingroup(self):
        """Naming only the outgroups reads at the MRCA of the other tips. The
        ingroup used to default to every tip, outgroups included, which read
        at the root and made grade() refuse the overlapping lists."""
        named = self._posterior(ingroup_samples=["h", "c", "b"],
                                outgroup_samples=["g"])
        np.testing.assert_array_equal(
            self._posterior(outgroup_samples=["g"]), named)
        assert np.abs(named - self._posterior()).max() > 1e-4

    def test_individual_names_its_haplotype_tips(self):
        """An ingroup individual names its haplotype tips, as on the ladder
        path. It used to raise that the individual is not a tip."""
        newick = "((h:0.01,((c_h0:0.01,c_h1:0.01):0.01,b:0.02):0.03):0.02,g:0.07);"
        site = Site(chrom="1", pos=1, alleles=("A", "C"), tip_alleles={
            "h": "A", "c_h0": "A", "c_h1": "C", "b": "C", "g": "A"})

        def run(ingroup):
            inf = FixedTreeInference(
                [site], JC69(), tree=anc.FixedTree.from_newick(newick),
                ingroup_samples=ingroup, progress=False)
            return inf._resolved_ingroup, next(iter(inf.infer()))[1].values

        for individual, haplotypes in ((["c"], ["c_h0", "c_h1"]),
                                       (["c", "b"], ["c_h0", "c_h1", "b"])):
            ingroup, values = run(individual)
            assert ingroup == tuple(haplotypes)
            np.testing.assert_array_equal(values, run(haplotypes)[1])

    def test_label_off_the_tree_raises(self):
        """A sample present in the data but absent from the tree cannot set
        the reporting node."""
        site = Site(chrom="1", pos=1, alleles=("A", "C"),
                    tip_alleles={**self.SITE.tip_alleles, "x": "A"})
        with pytest.raises(ValueError, match="not tips of the tree"):
            FixedTreeInference(
                [site], JC69(), tree=TskitLocalTree.from_newick(self.NEWICK),
                ingroup_samples=["c", "x"])

    def test_tip_absent_from_the_data_raises(self):
        """A leaf name matching no sample would be scored as missing data at
        every site, so it is refused."""
        mistyped = self.NEWICK.replace("g:", "gorilla:")
        with pytest.raises(ValueError, match="absent from the data"):
            FixedTreeInference(
                [self.SITE], JC69(), tree=anc.FixedTree.from_newick(mistyped))

    def test_single_label_reports_at_that_tip(self, caplog):
        """One named tip is its own reporting node: the posterior is a point
        mass on the allele it carries, and the run warns."""
        import logging

        with caplog.at_level(logging.WARNING, logger="ancestree"):
            values = self._posterior(ingroup_samples=["b"])
        np.testing.assert_allclose(values, np.eye(4)[1])
        assert any("ingroup is a single sample" in r.getMessage()
                   for r in caplog.records)

    def test_ingroup_weight_is_refused(self):
        with pytest.raises(ValueError, match="does not apply"):
            self._posterior(
                ingroup_weight=anc.KingmanIngroupWeight(["c", "b"]))
