# Chimpanzee sequence of the EPO and T2T-apes alignments, chr1

Positions where the GRCh38 base and the chimpanzee base of both alignments are called (EPO positions covered by more than one block dropped: 0; positions where the two alignments' human bases differ, excluded: 0). Chimpanzee disagreement = fraction of positions whose two chimpanzee bases differ. Divergence = fraction of positions whose chimpanzee base differs from the human base, under each alignment.

| positions | n positions | chimpanzee disagreement | human-chimpanzee divergence, EPO | human-chimpanzee divergence, T2T-apes |
|---|---|---|---|---|
| all | 200,780,557 | 0.15% | 1.24% | 1.21% |
| inside the strict mask | 169,844,537 | 0.11% | 1.15% | 1.14% |

Windows of 10,000 bp with at least 1,000 such positions: 20,949 (200,750,279 positions). Flagged: chimpanzee disagreement above 1%, 347 windows (2,686,405 positions).

| windows | human-chimpanzee divergence, EPO | human-chimpanzee divergence, T2T-apes |
|---|---|---|
| flagged, median (5th-95th percentile over windows) | 2.81% (1.38%-9.92%) | 1.45% (0.86%-3.12%) |
| all other usable, pooled | 1.21% | 1.20% |

Share of the excess EPO divergence (EPO minus T2T-apes divergent positions, usable windows) that falls into flagged windows: 69.2%.
