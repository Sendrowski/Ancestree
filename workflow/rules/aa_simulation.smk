# Simulation of the ancestral-allele release under the outgroups of either
# alignment.
#
# Modularized rule file, ``include:``-d at the end of workflow/Snakefile.
# One msprime replicate per seed of the EPO simulation carries every outgroup
# of both alignments, so the scenarios share the ingroup, the genealogy and
# the truth and differ only in the outgroups read and their gaps:
#
# - ``epo``: the nine EPO outgroups with the gaps of the EPO simulation;
# - ``epo_subset``: chimpanzee, bonobo, gorilla, Sumatran orangutan and
#   gibbon (standing in for the siamang) with the same EPO gaps;
# - ``t2t``: the six T2T-apes outgroups with the gaps of the T2T-apes
#   alignment at the same eligible positions of the same chr1 chunk.
#
# Each scenario runs the release configuration: local-tree mode, the ingroup
# MRCA at sample-polymorphic rows, the ingroup--Pan node at the other rows and
# at the invariant patterns, one rate per site class.
#
# Build with::
#
#     snakemake --profile workflow/profiles/slurm results/reports/aa_simulation.md
#
# ``DATA`` / ``REPORTS`` / ``EPO_SIMULATION`` / ``EPO_SIMULATION_REGIONS`` /
# ``EPO_SIMULATION_SEEDS`` / ``EPO_N_ENSEMBLE`` come from the including Snakefile.

#: Outgroup tips of the joint replicate, in sample order after the human
#: haplotypes: the nine EPO outgroups, then the Bornean orangutan and the
#: siamang.
AA_SIM_OUTGROUPS = [
    "pan_troglodytes", "pan_paniscus", "gorilla_gorilla", "pongo_abelii",
    "nomascus_leucogenys", "macaca_mulatta", "macaca_fascicularis",
    "chlorocebus_sabaeus", "microcebus_murinus", "pongo_pygmaeus",
    "symphalangus_syndactylus",
]
#: T2T-apes outgroups in the column order of the T2T alignment.
AA_SIM_T2T_SPECIES = [
    "pan_troglodytes", "pan_paniscus", "gorilla_gorilla", "pongo_abelii",
    "pongo_pygmaeus", "symphalangus_syndactylus",
]
#: Outgroups read by each scenario, and the gap source with its column order.
AA_SIM_SCENARIOS = dict(
    epo=dict(outgroups=AA_SIM_OUTGROUPS[:9], gaps="epo"),
    epo_subset=dict(outgroups=AA_SIM_OUTGROUPS[:5], gaps="epo"),
    t2t=dict(outgroups=AA_SIM_T2T_SPECIES, gaps="t2t"),
)
AA_SIM_GAP_SPECIES = dict(epo=AA_SIM_OUTGROUPS[:9], t2t=AA_SIM_T2T_SPECIES)
AA_SIM_RUNS = ["mrca", "pan", "patterns"]
AA_SIM_PAN = ["pan_troglodytes", "pan_paniscus"]
#: Invariant positions scored per pattern, as AA_N_REPRESENTATIVES.
AA_SIM_N_REPRESENTATIVES = 16
# EPO_SIMULATION with two further splits, in generations.
# OP (Sumatran/Bornean orangutan): matched to the T2T-apes chr1 divergence
# d(abelii, pygmaeus) = 0.003355 against d(chimpanzee, bonobo) = 0.004043,
# so OP + 2 * 30,000 = 0.830 * (CB + 2 * 30,000), giving 44,000. Published
# estimates bracket it: about 400 ka under isolation with migration (Locke et
# al. 2011, Nature 469:529), 17,000 generations on this scale (HCB = 274,000
# for about 6.5 Ma), and 3.38 Ma for the deepest Pongo split (Nater et al.
# 2017, Curr Biol 27:3487), 142,000 generations.
# NS (Nomascus/Symphalangus): the near-simultaneous gibbon genus radiation at
# about 5 Ma (Carbone et al. 2014, Nature 513:195), 211,000 generations. No
# scenario reads both tips, and the T2T-apes divergence of human from siamang
# (0.0381) matches the EPO divergence of human from gibbon (0.0377).
_EPO_SPLITS = EPO_SIMULATION["splits"]
AA_SIMULATION = dict(EPO_SIMULATION, splits=dict(
    _EPO_SPLITS, OP=int(round(0.830 * (_EPO_SPLITS["CB"] + 60_000) - 60_000, -3)),
    NS=int(round(5.0 / 6.5 * _EPO_SPLITS["HCB"], -3))))

wildcard_constraints:
    aa_sim_seed = r"\d+",
    aa_sim_scenario = r"epo|epo_subset|t2t",
    aa_sim_run = r"mrca|pan|patterns",


def _aa_sim_region(w) -> str:
    """The analysed chr1 chunk whose gaps a replicate carries."""
    return EPO_SIMULATION_REGIONS[int(w.aa_sim_seed) - 1]


rule simulate_aa_scenario:
    """One replicate with the outgroups of both alignments."""
    output:
        trees = f"{DATA}/aa_simulation_seed{{aa_sim_seed}}.trees",
        meta = f"{DATA}/aa_simulation_seed{{aa_sim_seed}}_meta.json",
    params:
        config = AA_SIMULATION,
        outgroups = AA_SIM_OUTGROUPS,
    resources:
        runtime = 30,
    conda:
        "../envs/bench.yml"
    script:
        "../scripts/simulate_aa_scenario.py"


rule extract_aa_simulation_t2t_gaps:
    """T2T-apes gap mask of one replicate at the eligible positions of the
    chunk the EPO gaps come from."""
    input:
        region_meta = lambda w: f"{DATA}/msl_polymorphic_{_aa_sim_region(w)}_meta.json",
        panel = lambda w: f"{DATA}/epo_panel_{_aa_sim_region(w)}.npz",
        alignment = f"{DATA}/aa_t2t_alignment_chr1.npz",
    output:
        npz = f"{DATA}/aa_simulation_t2t_gaps_seed{{aa_sim_seed}}.npz",
    params:
        length = EPO_SIMULATION["length"],
    resources:
        runtime = 20,
        mem_mb = 24000,
    conda:
        "../envs/bench.yml"
    script:
        "../scripts/extract_aa_simulation_t2t_gaps.py"


rule build_aa_simulation_panel:
    """Release panel of one scenario of one replicate, with the truth at
    every position."""
    input:
        trees = f"{DATA}/aa_simulation_seed{{aa_sim_seed}}.trees",
        meta = f"{DATA}/aa_simulation_seed{{aa_sim_seed}}_meta.json",
        gaps = lambda w: (
            f"{DATA}/epo_simulation_gaps_seed{w.aa_sim_seed}.npz"
            if AA_SIM_SCENARIOS[w.aa_sim_scenario]["gaps"] == "epo"
            else f"{DATA}/aa_simulation_t2t_gaps_seed{w.aa_sim_seed}.npz"),
    output:
        npz = f"{DATA}/aa_simulation_panel_{{aa_sim_scenario}}_seed{{aa_sim_seed}}.npz",
        meta = f"{DATA}/aa_simulation_panel_{{aa_sim_scenario}}_seed{{aa_sim_seed}}_meta.json",
    params:
        outgroups = lambda w: AA_SIM_SCENARIOS[w.aa_sim_scenario]["outgroups"],
        all_outgroups = AA_SIM_OUTGROUPS,
        gap_species = lambda w: AA_SIM_GAP_SPECIES[AA_SIM_SCENARIOS[w.aa_sim_scenario]["gaps"]],
        n_representatives = AA_SIM_N_REPRESENTATIVES,
    resources:
        runtime = 30,
        mem_mb = 12000,
    conda:
        "../envs/bench.yml"
    script:
        "../scripts/build_aa_simulation_panel.py"


rule infer_aa_simulation:
    """Local-tree posteriors of one release run on one scenario of one
    replicate."""
    input:
        npz = f"{DATA}/aa_simulation_panel_{{aa_sim_scenario}}_seed{{aa_sim_seed}}.npz",
        meta = f"{DATA}/aa_simulation_panel_{{aa_sim_scenario}}_seed{{aa_sim_seed}}_meta.json",
    output:
        npz = f"{DATA}/aa_simulation_local_tree_{{aa_sim_scenario}}_seed{{aa_sim_seed}}_{{aa_sim_run}}.npz",
    params:
        pan = AA_SIM_PAN,
        n_ensemble = EPO_N_ENSEMBLE,
    threads: 2
    resources:
        runtime = 60,
        mem_mb = 16000,
    conda:
        "../envs/bench.yml"
    script:
        "../scripts/infer_aa_simulation.py"


rule summarise_aa_simulation:
    """Spectra, divergence counts and Brier sums of every scenario of one
    replicate against the truth."""
    input:
        panels = expand(f"{DATA}/aa_simulation_panel_{{scenario}}_seed{{{{aa_sim_seed}}}}.npz",
                        scenario=list(AA_SIM_SCENARIOS)),
        runs = expand(
            f"{DATA}/aa_simulation_local_tree_{{scenario}}_seed{{{{aa_sim_seed}}}}_{{run}}.npz",
            scenario=list(AA_SIM_SCENARIOS), run=AA_SIM_RUNS),
    output:
        json = f"{DATA}/aa_simulation_summary_seed{{aa_sim_seed}}.json",
    params:
        scenarios = list(AA_SIM_SCENARIOS),
        runs = AA_SIM_RUNS,
    resources:
        runtime = 20,
        mem_mb = 8000,
    conda:
        "../envs/bench.yml"
    script:
        "../scripts/summarise_aa_simulation.py"


rule report_aa_simulation:
    """The release configuration under each scenario against the truth,
    summed over the replicates."""
    input:
        replicates = expand(f"{DATA}/aa_simulation_summary_seed{{seed}}.json",
                            seed=EPO_SIMULATION_SEEDS),
        pilot = f"{REPORTS}/aa_pilot.json",
    output:
        json = f"{REPORTS}/aa_simulation.json",
        md = f"{REPORTS}/aa_simulation.md",
    params:
        scenarios = {k: v["outgroups"] for k, v in AA_SIM_SCENARIOS.items()},
        config = dict(AA_SIMULATION, n_ensemble=EPO_N_ENSEMBLE,
                      n_representatives=AA_SIM_N_REPRESENTATIVES),
    resources:
        runtime = 10,
    conda:
        "../envs/bench.yml"
    script:
        "../scripts/report_aa_simulation.py"
