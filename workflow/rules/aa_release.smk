# Genome-wide human ancestral alleles for the archived release.
#
# Modularized rule file, ``include:``-d from workflow/Snakefile. Local-tree
# mode with 20 MSL haplotypes from the 1000 Genomes 30x phased release as the
# ingroup inside the 1000 Genomes strict accessibility mask, the reference
# sequence alone outside it, and primate outgroups from either the Ensembl
# EPO alignment or the T2T-apes Cactus alignment. Every chromosome is cut
# into segments that run as separate jobs.
#
# ``DATA`` / ``REPORTS`` / ``EPO_URL`` / ``EPO_ROOT`` come from the including
# Snakefile.

AA_ROOT = "external/aa_release"
AA_1KG_URL = ("https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/"
              "1000G_2504_high_coverage")
AA_1KG_PHASED = (f"{AA_1KG_URL}/working/20201028_3202_phased/"
                 "CCDG_14151_B01_GRM_WGS_2020-08-05_{chrom}.filtered.shapeit2-duohmm-phased.vcf.gz")
AA_1KG_PHASED_X = (f"{AA_1KG_URL}/working/20201028_3202_phased/"
                   "CCDG_14151_B01_GRM_WGS_2020-08-05_chrX.filtered.eagle2-phased.v2.vcf.gz")
#: chrY has no phased release; its haploid calls need none.
AA_1KG_RAW_Y = (f"{AA_1KG_URL}/working/20201028_3202_raw_GT_with_annot/"
                "20201028_CCDG_14151_B01_GRM_WGS_2020-08-05_chrY.recalibrated_variants.vcf.gz")
AA_1KG_PED = f"{AA_1KG_URL}/20130606_g1k_3202_samples_ped_population.txt"
AA_STRICT_MASK = ("https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/"
                  "1000_genomes_project/working/20160622_genome_mask_GRCh38/"
                  "StrictMask/20160622.allChr.mask.bed")
AA_T2T_URL = "https://cgl.gi.ucsc.edu/data/cactus/t2t-apes/8-t2t-apes-2023v2"
AA_T2T_MAF = "8-t2t-apes-2023v2.hg38.maf.gz"
AA_ROULETTE_URL = "https://genetics.bwh.harvard.edu/downloads/Vova/Roulette"
AA_HAPMAP_URL = ("https://stdpopsim.s3-us-west-2.amazonaws.com/genetic_maps/HomSap/"
                 "HapMapII_GRCh38.tar.gz")

localrules: download_1kg_phased, download_1kg_ped, download_strict_mask, download_t2t_maf,
    download_aa_epo_part, download_roulette, download_aa_hapmap

wildcard_constraints:
    chrom = r"chr[0-9XY]+",


rule download_1kg_phased:
    """The 1000 Genomes 30x VCF of one chromosome with its index: the phased
    release, or the raw calls of chrY."""
    output:
        vcf = f"{AA_ROOT}/1kg_phased/{{chrom}}.vcf.gz",
        tbi = f"{AA_ROOT}/1kg_phased/{{chrom}}.vcf.gz.tbi",
    params:
        url = lambda w: dict(chrX=AA_1KG_PHASED_X, chrY=AA_1KG_RAW_Y).get(
            w.chrom, AA_1KG_PHASED.format(chrom=w.chrom)),
    shell:
        "curl -sS --fail -L -o {output.vcf} {params.url} && "
        "curl -sS --fail -L -o {output.tbi} {params.url}.tbi && "
        "gzip -t {output.vcf}"


rule download_1kg_ped:
    """Sex and population of the 3,202 samples of the 30x release."""
    output:
        ped = f"{AA_ROOT}/1kg_samples_ped_population.txt",
    params:
        url = AA_1KG_PED,
    shell:
        "curl -sS --fail -L -o {output.ped} {params.url}"


rule download_strict_mask:
    """The 1000 Genomes strict accessibility mask on GRCh38."""
    output:
        bed = f"{AA_ROOT}/20160622.allChr.mask.bed",
    params:
        url = AA_STRICT_MASK,
    shell:
        "curl -sS --fail -L -o {output.bed} {params.url}"


rule download_t2t_maf:
    """The T2T-apes 8-way Cactus alignment projected onto hg38, checked
    against its published md5."""
    output:
        maf = f"{AA_ROOT}/t2t_apes/{AA_T2T_MAF}",
    params:
        url = f"{AA_T2T_URL}/{AA_T2T_MAF}",
    shell:
        "curl -sS --fail -L -o {output.maf} {params.url} && "
        "test \"$(md5sum < {output.maf} | cut -d' ' -f1)\" = "
        "\"$(curl -sS --fail -L {params.url}.md5 | cut -d' ' -f1)\""


#: Chromosomes of the release, in the naming of the 1000 Genomes VCFs.
AA_CHROMS = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"]
#: T2T-apes genomes by GenBank accession, nearest to human first. Chimpanzee
#: and bonobo form the sister clade of human.
AA_T2T_SPECIES = {
    "GCA_028858775.2": "pan_troglodytes", "GCA_029289425.2": "pan_paniscus",
    "GCA_029281585.2": "gorilla_gorilla", "GCA_028885655.2": "pongo_abelii",
    "GCA_028885625.2": "pongo_pygmaeus", "GCA_028878055.2": "symphalangus_syndactylus",
}


rule split_t2t_maf:
    """Split the whole-genome T2T-apes MAF by the hg38 chromosome of each
    block's reference row, keeping the primary chromosomes."""
    input:
        maf = rules.download_t2t_maf.output.maf,
    output:
        mafs = expand(f"{AA_ROOT}/t2t_apes/hg38_{{chrom}}.maf.gz", chrom=AA_CHROMS),
    params:
        root = f"{AA_ROOT}/t2t_apes",
        chroms = " ".join(AA_CHROMS),
    resources:
        runtime = 180,
        mem_mb = 4000,
    shell:
        r"""
        zcat {input.maf} | awk -v root={params.root} -v keep="{params.chroms}" '
            BEGIN {{ RS = ""; n = split(keep, k, " "); for (i = 1; i <= n; i++) ok[k[i]] = 1 }}
            {{
                if (match($0, /\ns\thg38\.[^\t]+\t/) == 0 && match($0, /^s\thg38\.[^\t]+\t/) == 0) next
                line = substr($0, RSTART, RLENGTH); sub(/^\n/, "", line)
                split(line, f, "\t"); chrom = substr(f[2], 6)
                if (!(chrom in ok)) next
                print $0 "\n" | ("gzip -1 > " root "/hg38_" chrom ".maf.gz")
            }}'
        for c in {params.chroms}; do
            f={params.root}/hg38_$c.maf.gz
            [ -e $f ] || printf '' | gzip > $f
        done
        """


rule extract_t2t_alignment:
    """The T2T-apes alignment of one chromosome projected onto hg38."""
    input:
        maf = f"{AA_ROOT}/t2t_apes/hg38_{{chrom}}.maf.gz",
    output:
        npz = f"{DATA}/aa_t2t_alignment_{{chrom}}.npz",
        meta = f"{DATA}/aa_t2t_alignment_{{chrom}}_meta.json",
    params:
        species = list(AA_T2T_SPECIES),
        chrom = lambda w: w.chrom,
        human = lambda w: f"hg38.{w.chrom}",
        first_human_row = True,
    resources:
        runtime = 120,
        mem_mb = 32000,
    conda:
        "../envs/bench.yml"
    script:
        "../scripts/extract_epo_alignment.py"


#: The first ten MSL samples of the 1000 Genomes VCF order, which the
#: manuscript's EPO comparison uses for its 20 haplotypes, from the 87 that
#: PolarBEAR keeps (trio children removed).
AA_AUTOSOME_SAMPLES = ["HG03052", "HG03054", "HG03055", "HG03057", "HG03058",
                       "HG03060", "HG03061", "HG03063", "HG03064", "HG03066"]
#: The first ten female MSL samples of those 87, diploid along chrX.
AA_X_SAMPLES = ["HG03052", "HG03055", "HG03058", "HG03061", "HG03064",
                "HG03073", "HG03079", "HG03082", "HG03085", "HG03086"]


def aa_y_samples(ped: str, panel: str) -> list[str]:
    """The first twenty male samples of the MSL panel, one chrY haplotype
    each.

    :param ped: The 1000 Genomes sample table, sex in its fifth column.
    :param panel: The MSL panel, one sample id per line.
    """
    with open(ped, encoding="utf-8") as f:
        male = {r.split()[1] for r in f if r.split()[4:5] == ["1"]}
    with open(panel, encoding="utf-8") as f:
        return [s for s in (line.split()[0] for line in f if line.strip()) if s in male][:20]


rule extract_1kg_haplotypes:
    """The sampled MSL haplotypes of one chromosome: their non-reference and
    missing bases."""
    input:
        # The tables chrY's samples are chosen from.
        unpack(lambda w: dict(ped=rules.download_1kg_ped.output.ped,
                              panel=MSL_REAL_DATA_FILES["msl_panel"])
               if w.chrom == "chrY" else {}),
        vcf = rules.download_1kg_phased.output.vcf,
        tbi = rules.download_1kg_phased.output.tbi,
    output:
        npz = f"{DATA}/aa_1kg_haplotypes_{{chrom}}.npz",
        meta = f"{DATA}/aa_1kg_haplotypes_{{chrom}}_meta.json",
    params:
        samples = lambda w, input: dict(chrX=AA_X_SAMPLES).get(w.chrom) or (
            aa_y_samples(input.ped, input.panel) if w.chrom == "chrY"
            else AA_AUTOSOME_SAMPLES),
        ploidy = lambda w: 1 if w.chrom == "chrY" else 2,
    resources:
        runtime = 120,
        mem_mb = 16000,
    conda:
        "../envs/bench.yml"
    script:
        "../scripts/extract_1kg_haplotypes.py"


#: GRCh38 chromosome lengths in bp.
AA_CHROM_LENGTHS = dict(
    chr1=248_956_422, chr2=242_193_529, chr3=198_295_559, chr4=190_214_555,
    chr5=181_538_259, chr6=170_805_979, chr7=159_345_973, chr8=145_138_636,
    chr9=138_394_717, chr10=133_797_422, chr11=135_086_622, chr12=133_275_309,
    chr13=114_364_328, chr14=107_043_718, chr15=101_991_189, chr16=90_338_345,
    chr17=83_257_441, chr18=80_373_285, chr19=58_617_616, chr20=64_444_167,
    chr21=46_709_983, chr22=50_818_468, chrX=156_040_895, chrY=57_227_415,
)
#: Segment length, each segment one inference job.
AA_SEGMENT_BP = 6_250_000
#: Autosomal mutation rate per site per generation.
AA_MU = 1.25e-8
#: The GRCh38 pseudoautosomal regions of each sex chromosome, 1-based
#: inclusive. They recombine and take the autosomal settings on chrX, and chrY
#: leaves them unannotated.
AA_PARS = dict(chrX=[(10_001, 2_781_479), (155_701_383, 156_030_895)],
               chrY=[(10_001, 2_781_479), (56_887_903, 57_217_415)])
#: Mutation rate relative to the autosomes, 2(2 + a) / (3(1 + a)) on chrX and
#: 2a / (1 + a) on chrY for a male-to-female germline mutation ratio a = 4.
AA_MU_FACTOR = dict(chrX=0.8, chrY=1.6)
#: CpG-to-other mutation rate ratio where no Roulette map exists (chrX,
#: chrY), the median of the per-segment fits over chr1 under EPO's tree.
AA_CPG_RATE_RATIO = 4.15
#: chrY recombination rate per bp per generation outside the PARs, near zero
#: so that one genealogy spans it.
AA_Y_REC_RATE = 1e-12
#: The Ensembl EPO alignment files of each chromosome.
AA_EPO_PARTS = dict(
    chr1=9, chr2=7, chr3=6, chr4=6, chr5=5, chr6=6, chr7=7, chr8=4, chr9=5,
    chr10=5, chr11=5, chr12=4, chr13=3, chr14=3, chr15=3, chr16=4, chr17=4,
    chr18=2, chr19=4, chr20=2, chr21=2, chr22=2, chrX=7, chrY=1,
)
AA_N_ENSEMBLE = 64
#: Invariant positions scored per pattern and segment.
AA_N_REPRESENTATIVES = 16
#: Fewest aligned strict-mask bp a segment needs for its sample run. Below it,
#: as in centromeres and acrocentric short arms, the whole segment takes the
#: reference run.
AA_MIN_SAMPLE_BP = 5_000
AA_RUNS = ["sample_mrca", "sample_pan", "sample_patterns", "reference_pan"]
#: Each alignment's Pan species, whose common ancestor with the ingroup is the
#: focal node of ingroup-fixed sites.
AA_PAN = dict(epo=["pan_troglodytes", "pan_paniscus"],
              t2t=["GCA_028858775.2", "GCA_029289425.2"])


def _aa_fmt(bp: int) -> str:
    """Segment bound as written in a region name."""
    if bp == 0:
        return "0"
    return f"{bp // 1_000_000}M" if bp % 1_000_000 == 0 else str(bp)


def aa_segments(chrom: str) -> list[str]:
    """Region names ``<chrom>_<start>_<end>`` of one chromosome's segments,
    covering positions ``start + 1`` to ``end``. On chrX each PAR is a
    segment of its own."""
    length = AA_CHROM_LENGTHS[chrom]
    if chrom == "chrX":
        lo, hi = AA_PARS["chrX"][0][1], AA_PARS["chrX"][1][0] - 1
        bounds = [0] + list(range(lo, hi, AA_SEGMENT_BP)) + [hi, length]
    else:
        bounds = list(range(0, length, AA_SEGMENT_BP)) + [length]
    return [f"{chrom}_{_aa_fmt(a)}_{_aa_fmt(b)}" for a, b in zip(bounds[:-1], bounds[1:])]


def _aa_in_par(region: str) -> bool:
    """Whether a chrX segment is one of the PARs."""
    chrom, lo, hi = _aa_bounds(region)
    return chrom == "chrX" and (hi <= AA_PARS["chrX"][0][1] or lo >= AA_PARS["chrX"][1][0] - 1)


def _aa_mu(region: str) -> float:
    """The mutation rate of a segment."""
    chrom = _aa_bounds(region)[0]
    return AA_MU * (1.0 if _aa_in_par(region) else AA_MU_FACTOR.get(chrom, 1.0))


def _aa_rec_map(region: str) -> list[str]:
    """The HapMap II recombination map of a segment's chromosome, none on chrY."""
    chrom = _aa_bounds(region)[0]
    if chrom == "chrY":
        return []
    if chrom == "chr1":
        return [EPO_REC_MAP]
    return [f"{AA_ROOT}/hapmap/genetic_map_Hg38_{chrom}.txt"]


def _aa_roulette(region: str) -> list[str]:
    """The Roulette rates of an autosomal segment, none on chrX and chrY."""
    chrom = _aa_bounds(region)[0]
    if chrom in ("chrX", "chrY"):
        return []
    return [f"{DATA}/roulette_{region}.npz" if chrom == "chr1"
            else f"{DATA}/aa_roulette_{region}.npz"]


def _aa_bounds(region: str) -> tuple[str, int, int]:
    """Chromosome, start and end of a region name."""
    chrom, lo, hi = region.rsplit("_", 2)
    parse = lambda v: int(v[:-1]) * 1_000_000 if v.endswith("M") else int(v)
    return chrom, parse(lo), parse(hi)


def _aa_alignment(w) -> list[str]:
    """The alignment files covering a region's chromosome."""
    chrom = _aa_bounds(w.region)[0]
    if w.aln == "t2t":
        return [f"{DATA}/aa_t2t_alignment_{chrom}.npz"]
    if chrom == "chr1":
        return expand(f"{DATA}/epo_alignment_chr1_{{part}}.npz", part=EPO_CHR1_PARTS)
    return [f"{DATA}/aa_epo_alignment_{chrom}_{part}.npz"
            for part in range(1, AA_EPO_PARTS[chrom] + 1)]


wildcard_constraints:
    aln = r"epo|t2t",
    aa_run = r"(sample|reference)_(mrca|pan|patterns)",


rule download_aa_epo_part:
    """One file of the Ensembl 10-primate EPO alignment."""
    output:
        maf = f"{EPO_ROOT}/10_primates_{{chrom}}/10_primates.epo.{{chrom}}_{{part}}.maf.gz",
    params:
        url = lambda w: (f"{EPO_URL}/maf/ensembl-compara/multiple_alignments/10_primates.epo/"
                         f"10_primates.epo.{w.chrom.removeprefix('chr')}_{w.part}.maf.gz"),
    shell:
        "curl -sS --fail -L -o {output.maf} {params.url}"


rule extract_aa_epo_part:
    """One EPO alignment file projected onto GRCh38."""
    input:
        maf = f"{EPO_ROOT}/10_primates_{{chrom}}/10_primates.epo.{{chrom}}_{{part}}.maf.gz",
    output:
        npz = f"{DATA}/aa_epo_alignment_{{chrom}}_{{part}}.npz",
        meta = f"{DATA}/aa_epo_alignment_{{chrom}}_{{part}}_meta.json",
    params:
        species = EPO_SPECIES,
        chrom = lambda w: w.chrom.removeprefix("chr"),
    resources:
        runtime = 60,
        mem_mb = 16000,
    conda:
        "../envs/bench.yml"
    script:
        "../scripts/extract_epo_alignment.py"


rule download_roulette:
    """The Roulette mutation-rate VCF of one autosome, with its index."""
    output:
        vcf = f"{AA_ROOT}/roulette/{{chrom}}.vcf.bgz",
        csi = f"{AA_ROOT}/roulette/{{chrom}}.vcf.bgz.csi",
    params:
        url = lambda w: (f"{AA_ROULETTE_URL}/{w.chrom.removeprefix('chr')}"
                         "_rate_v5.2_TFBS_correction_all.vcf.bgz"),
    shell:
        "curl -sS --fail -L -o {output.vcf} {params.url} && "
        "curl -sS --fail -L -o {output.csi} {params.url}.csi"


rule fetch_aa_roulette:
    """Roulette rates over one autosomal segment beyond chr1."""
    input:
        vcf = lambda w: f"{AA_ROOT}/roulette/{_aa_bounds(w.region)[0]}.vcf.bgz",
        csi = lambda w: f"{AA_ROOT}/roulette/{_aa_bounds(w.region)[0]}.vcf.bgz.csi",
    output:
        npz = f"{DATA}/aa_roulette_{{region}}.npz",
    params:
        chrom = lambda w: _aa_bounds(w.region)[0],
        start = lambda w: _aa_bounds(w.region)[1],
        end = lambda w: _aa_bounds(w.region)[2],
    resources:
        runtime = 30,
        mem_mb = 8000,
    conda:
        "../envs/bench.yml"
    script:
        "../scripts/fetch_aa_roulette.py"


rule download_aa_hapmap:
    """The HapMap II recombination maps on GRCh38, chrX included."""
    output:
        maps = expand(f"{AA_ROOT}/hapmap/genetic_map_Hg38_{{chrom}}.txt",
                      chrom=[c for c in AA_CHROMS if c != "chrY"]),
    params:
        url = AA_HAPMAP_URL,
        root = f"{AA_ROOT}/hapmap",
    shell:
        "curl -sS --fail -L {params.url} | tar xz -C {params.root} && "
        "touch {output.maps}"


rule build_aa_panel:
    """Site panel of one segment under one alignment."""
    input:
        haplotypes = lambda w: f"{DATA}/aa_1kg_haplotypes_{_aa_bounds(w.region)[0]}.npz",
        mask = rules.download_strict_mask.output.bed,
        alignment = _aa_alignment,
    output:
        npz = f"{DATA}/aa_panel_{{aln}}_{{region}}.npz",
        meta = f"{DATA}/aa_panel_{{aln}}_{{region}}_meta.json",
    params:
        chrom = lambda w: _aa_bounds(w.region)[0],
        start = lambda w: _aa_bounds(w.region)[1],
        end = lambda w: _aa_bounds(w.region)[2],
        mu = lambda w: _aa_mu(w.region),
        n_representatives = AA_N_REPRESENTATIVES,
        min_sample_bp = AA_MIN_SAMPLE_BP,
        excluded = lambda w: AA_PARS["chrY"] if _aa_bounds(w.region)[0] == "chrY" else [],
    resources:
        runtime = 30,
        mem_mb = 16000,
    conda:
        "../envs/bench.yml"
    script:
        "../scripts/build_aa_panel.py"


rule infer_aa_local_tree:
    """Local-tree posteriors of one run on one segment."""
    input:
        npz = f"{DATA}/aa_panel_{{aln}}_{{region}}.npz",
        meta = f"{DATA}/aa_panel_{{aln}}_{{region}}_meta.json",
        rec_map = lambda w: _aa_rec_map(w.region),
        roulette = lambda w: _aa_roulette(w.region),
    output:
        npz = f"{DATA}/aa_local_tree_{{aln}}_{{region}}_{{aa_run}}.npz",
    params:
        pan = lambda w: AA_PAN[w.aln],
        n_ensemble = AA_N_ENSEMBLE,
        cpg_rate_ratio = AA_CPG_RATE_RATIO,
        rec_rate = lambda w: AA_Y_REC_RATE if _aa_bounds(w.region)[0] == "chrY" else 1e-8,
    threads: 2
    resources:
        runtime = 60,
        mem_mb = 32000,
    conda:
        "../envs/bench.yml"
    script:
        "../scripts/infer_aa_local_tree.py"


rule assemble_aa_region:
    """Release rows of one segment, one estimate per annotated position."""
    input:
        npz = f"{DATA}/aa_panel_{{aln}}_{{region}}.npz",
        meta = f"{DATA}/aa_panel_{{aln}}_{{region}}_meta.json",
        runs = expand(f"{DATA}/aa_local_tree_{{{{aln}}}}_{{{{region}}}}_{{run}}.npz", run=AA_RUNS),
    output:
        tsv = f"{DATA}/aa_release_{{aln}}_{{region}}.tsv.gz",
        npz = f"{DATA}/aa_release_{{aln}}_{{region}}.npz",
    params:
        runs = AA_RUNS,
    resources:
        runtime = 30,
        mem_mb = 16000,
    conda:
        "../envs/bench.yml"
    script:
        "../scripts/assemble_aa_region.py"


AA_PILOT_REGIONS = aa_segments("chr1")


rule compare_aa_pilot_region:
    """One chr1 segment of the release against the manuscript's estimates."""
    input:
        panel = f"{DATA}/epo_panel_{{region}}.npz",
        panel_meta = f"{DATA}/epo_panel_{{region}}_meta.json",
        mrca = f"{DATA}/epo_local_tree_{{region}}_sample_mrca_roulette_rate_out9.npz",
        node = f"{DATA}/epo_local_tree_{{region}}_sample_node_roulette_rate_out9.npz",
        release = expand(f"{DATA}/aa_release_{{aln}}_{{{{region}}}}.npz", aln=["epo", "t2t"]),
    output:
        json = f"{DATA}/aa_pilot_{{region}}.json",
    params:
        alignments = ["epo", "t2t"],
    resources:
        runtime = 20,
        mem_mb = 8000,
    conda:
        "../envs/bench.yml"
    script:
        "../scripts/compare_aa_pilot_region.py"


rule report_aa_pilot:
    """The chr1 pilot of the release against the manuscript's EPO comparison."""
    input:
        regions = expand(f"{DATA}/aa_pilot_{{region}}.json", region=AA_PILOT_REGIONS),
        runs = expand(f"{DATA}/aa_local_tree_{{aln}}_{{region}}_{{run}}.npz",
                      aln=["epo", "t2t"], region=AA_PILOT_REGIONS, run=AA_RUNS),
    output:
        json = f"{REPORTS}/aa_pilot.json",
        md = f"{REPORTS}/aa_pilot.md",
    conda:
        "../envs/bench.yml"
    script:
        "../scripts/report_aa_pilot.py"


rule report_aa_chimp_alignment:
    """The chimpanzee sequence of the EPO and T2T-apes alignments compared
    along chr1."""
    input:
        epo = expand(f"{DATA}/epo_alignment_chr1_{{part}}.npz", part=EPO_CHR1_PARTS),
        t2t = f"{DATA}/aa_t2t_alignment_chr1.npz",
        mask = rules.download_strict_mask.output.bed,
    output:
        json = f"{REPORTS}/aa_chimp_alignment.json",
        md = f"{REPORTS}/aa_chimp_alignment.md",
    params:
        window = 10_000,
        min_called = 1_000,
        threshold = 0.01,
    resources:
        runtime = 30,
        mem_mb = 48000,
    conda:
        "../envs/bench.yml"
    script:
        "../scripts/report_aa_chimp_alignment.py"


#: Posterior from which the FASTA writes a base in upper case.
AA_FASTA_MIN_CONFIDENCE = 0.9
AA_RELEASE_DIR = f"{RESULTS}/aa_release"


rule release_aa_chrom:
    """The release TSV (bgzipped, tabix-indexed) and FASTA of one chromosome."""
    input:
        tsv = lambda w: [f"{DATA}/aa_release_{w.aln}_{r}.tsv.gz" for r in aa_segments(w.chrom)],
        npz = lambda w: [f"{DATA}/aa_release_{w.aln}_{r}.npz" for r in aa_segments(w.chrom)],
    output:
        tsv = f"{AA_RELEASE_DIR}/{{aln}}/{{chrom}}.aa.tsv.gz",
        tbi = f"{AA_RELEASE_DIR}/{{aln}}/{{chrom}}.aa.tsv.gz.tbi",
        fasta = f"{AA_RELEASE_DIR}/{{aln}}/{{chrom}}.aa.fa.gz",
    params:
        chrom = lambda w: w.chrom,
        length = lambda w: AA_CHROM_LENGTHS[w.chrom],
        min_confidence = AA_FASTA_MIN_CONFIDENCE,
    resources:
        runtime = 60,
        mem_mb = 16000,
    conda:
        "../envs/bench.yml"
    script:
        "../scripts/make_aa_chrom_release.py"


rule release_aa:
    """Every chromosome of the release under one alignment."""
    input:
        expand(f"{AA_RELEASE_DIR}/{{{{aln}}}}/{{chrom}}.aa.{{ext}}", chrom=AA_CHROMS,
               ext=["tsv.gz", "tsv.gz.tbi", "fa.gz"]),
    output:
        touch(f"{AA_RELEASE_DIR}/{{aln}}/.complete"),


rule validate_aa_release_chrom:
    """One chromosome of the release against the Ensembl EPO ancestral
    sequence: agreement and the unfolded spectra of the sampled haplotypes."""
    input:
        release = lambda w: [f"{DATA}/aa_release_{w.aln}_{r}.npz" for r in aa_segments(w.chrom)],
        panel = lambda w: [f"{DATA}/aa_panel_{w.aln}_{r}.npz" for r in aa_segments(w.chrom)],
        meta = lambda w: [f"{DATA}/aa_panel_{w.aln}_{r}_meta.json" for r in aa_segments(w.chrom)],
        haplotypes = lambda w: f"{DATA}/aa_1kg_haplotypes_{w.chrom}.npz",
        epo = lambda w: (f"{EPO_ROOT}/homo_sapiens_ancestor_GRCh38/"
                         f"homo_sapiens_ancestor_{w.chrom.removeprefix('chr')}.fa"),
    output:
        json = f"{DATA}/aa_validation_{{aln}}_{{chrom}}.json",
    params:
        chrom = lambda w: w.chrom,
    resources:
        runtime = 60,
        mem_mb = 24000,
    conda:
        "../envs/sfs.yml"
    script:
        "../scripts/validate_aa_release_chrom.py"


rule report_aa_release_validation:
    """The release of one alignment against EPO over every chromosome."""
    input:
        json = expand(f"{DATA}/aa_validation_{{{{aln}}}}_{{chrom}}.json", chrom=AA_CHROMS),
    output:
        json = f"{REPORTS}/aa_validation_{{aln}}.json",
        md = f"{REPORTS}/aa_validation_{{aln}}.md",
        pdf = f"{REPORTS}/aa_validation_{{aln}}_sfs.pdf",
    conda:
        "../envs/sfs.yml"
    script:
        "../scripts/report_aa_release_validation.py"


#: The annotation recipe the README quotes and the bundle checks.
AA_RECIPE = "workflow/scripts/aa_annotate_vcf.sh"
#: Chromosome on which the bundle runs the recipe.
AA_RECIPE_CHROM = "chr21"


rule check_aa_release_recipe:
    """The README's annotation recipe on one chromosome of the 1000 Genomes
    VCF, read back through sfsutils."""
    input:
        tsv = f"{AA_RELEASE_DIR}/{{aln}}/{AA_RECIPE_CHROM}.aa.tsv.gz",
        vcf = f"{AA_ROOT}/1kg_phased/{AA_RECIPE_CHROM}.vcf.gz",
        tbi = f"{AA_ROOT}/1kg_phased/{AA_RECIPE_CHROM}.vcf.gz.tbi",
        mask = rules.download_strict_mask.output.bed,
        recipe = AA_RECIPE,
        validation = f"{DATA}/aa_validation_{{aln}}_{AA_RECIPE_CHROM}.json",
    output:
        json = f"{DATA}/aa_recipe_check_{{aln}}.json",
    params:
        samples = AA_AUTOSOME_SAMPLES,
        chrom = AA_RECIPE_CHROM,
    resources:
        runtime = 60,
        mem_mb = 8000,
    conda:
        "../envs/aa_bundle.yml"
    script:
        "../scripts/check_aa_release_recipe.py"


rule aa_release_readme:
    """The release README, filled from the validation, the recipe check, the
    chimpanzee alignment comparison and the version and commit recorded in the
    provenance."""
    input:
        complete = f"{AA_RELEASE_DIR}/{{aln}}/.complete",
        template = "workflow/templates/aa_release_README.md",
        validation = f"{REPORTS}/aa_validation_{{aln}}.json",
        check = f"{DATA}/aa_recipe_check_{{aln}}.json",
        recipe = AA_RECIPE,
        simulation = f"{REPORTS}/aa_simulation.json",
        provenance = f"{AA_RELEASE_DIR}/{{aln}}/provenance.tar.gz",
        chimp = rules.report_aa_chimp_alignment.output.json,
    output:
        md = f"{AA_RELEASE_DIR}/{{aln}}/README.md",
    params:
        fields = dict(min_confidence=AA_FASTA_MIN_CONFIDENCE, min_sample_bp=AA_MIN_SAMPLE_BP,
                      n_haplotypes=2 * len(AA_AUTOSOME_SAMPLES), cpg_rate_ratio=AA_CPG_RATE_RATIO,
                      n_ensemble=AA_N_ENSEMBLE),
    localrule: True
    conda:
        "../envs/sfs.yml"
    script:
        "../scripts/make_aa_release_readme.py"


rule aa_release_provenance:
    """The workflow, scripts and environment specifications the release was
    built from, with the commit and any uncommitted changes."""
    input:
        complete = f"{AA_RELEASE_DIR}/{{aln}}/.complete",
    output:
        tarball = f"{AA_RELEASE_DIR}/{{aln}}/provenance.tar.gz",
    localrule: True
    shell:
        r"""
        tmp=$(mktemp -d)
        trap 'rm -rf "$tmp"' EXIT
        git rev-parse HEAD > "$tmp/COMMIT"
        git diff HEAD -- workflow ancestree > "$tmp/uncommitted.diff"
        tar czf {output.tarball} --exclude=__pycache__ workflow pyproject.toml -C "$tmp" COMMIT uncommitted.diff
        """


rule aa_release_bundle:
    """Checksums over every file of the release, the last step of the bundle."""
    input:
        complete = f"{AA_RELEASE_DIR}/{{aln}}/.complete",
        readme = f"{AA_RELEASE_DIR}/{{aln}}/README.md",
        provenance = f"{AA_RELEASE_DIR}/{{aln}}/provenance.tar.gz",
    output:
        md5 = f"{AA_RELEASE_DIR}/{{aln}}/MD5SUMS",
    params:
        root = lambda w: f"{AA_RELEASE_DIR}/{w.aln}",
    resources:
        runtime = 60,
    shell:
        "cd {params.root} && md5sum *.aa.tsv.gz *.aa.tsv.gz.tbi *.aa.fa.gz "
        "README.md provenance.tar.gz > MD5SUMS"
