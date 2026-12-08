# Orientation damage to inferred genealogies

orientation damage on an ingroup-only 20-haplotype ARG panel: identical genotypes, identical seeds, one simulation, and one declared ancestral allele per orientation scheme. Every mis-orientation arm is paired per site against the true-ancestral-allele arm of the same ARG tool

Shared sites: 51,173 over 20,000,000 bp, 20 ingroup haplotypes, rf_max = 36.

Every excess is (mis-oriented arm) minus (true-ancestral-allele arm), so a positive value means the mis-orientation made the inferred genealogy worse.

## Mis-orientation rate per scheme

| scheme | mis-oriented sites | % of shared sites |
| --- | ---: | ---: |
| major_allele | 8,922 | 17.435 |
| random5 | 2,559 | 5.001 |
| freq_biased5 | 2,573 | 5.028 |
| fixed_tree_n1 | 146 | 0.285 |
| fixed_tree_n3 | 119 | 0.233 |

## tsinfer / major_allele, binned by bp to the nearest mis-oriented site

| bin | sites | mean normalised RF, true-AA arm | mean normalised RF, mis-oriented arm | excess normalised RF | SEM of excess | excess Kendall-Colijn (generations) | excess TMRCA rank correlation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (at a mis-oriented site) | 8,922 | 0.34592 | 0.38711 | +0.04119 | 0.00073 | +1.545e+05 | +0.22882 |
| (0, 100] | 3,870 | 0.34603 | 0.38100 | +0.03497 | 0.00110 | +1.734e+05 | +0.20278 |
| (100, 300] | 6,161 | 0.35467 | 0.38301 | +0.02834 | 0.00085 | +1.374e+05 | +0.18257 |
| (300, 700] | 8,437 | 0.36579 | 0.38926 | +0.02347 | 0.00073 | +1.119e+05 | +0.15267 |
| (700, 1500] | 9,581 | 0.37565 | 0.38613 | +0.01048 | 0.00067 | +5.039e+04 | +0.09049 |
| > 1500 | 14,202 | 0.39767 | 0.39294 | -0.00473 | 0.00049 | +1.011e+04 | +0.02313 |
| overall (all shared sites) | 51,173 | 0.37019 | 0.38794 | +0.01775 | 0.00030 | +8.728e+04 | +0.13837 |

## tsinfer / major_allele, binned by mis-oriented sites in the local tree interval

| bin | sites | mean normalised RF, true-AA arm | mean normalised RF, mis-oriented arm | excess normalised RF | SEM of excess | excess Kendall-Colijn (generations) | excess TMRCA rank correlation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 mis-oriented sites in the interval | 25,637 | 0.38406 | 0.38443 | +0.00037 | 0.00038 | +2.627e+04 | +0.05432 |
| exactly 1 | 12,887 | 0.36309 | 0.39171 | +0.02862 | 0.00059 | +8.614e+04 | +0.17527 |
| exactly 2 | 6,158 | 0.35578 | 0.39566 | +0.03988 | 0.00087 | +1.529e+05 | +0.21546 |
| exactly 3 | 2,628 | 0.34443 | 0.38512 | +0.04068 | 0.00131 | +2.15e+05 | +0.22816 |
| 4 to 6 | 2,856 | 0.33767 | 0.38412 | +0.04645 | 0.00127 | +2.629e+05 | +0.22012 |
| more than 6 | 1,007 | 0.35529 | 0.39992 | +0.04463 | 0.00212 | +4.228e+05 | +0.25001 |
| overall (all shared sites) | 51,173 | 0.37019 | 0.38794 | +0.01775 | 0.00030 | +8.728e+04 | +0.13837 |

## tsinfer / random5, binned by bp to the nearest mis-oriented site

| bin | sites | mean normalised RF, true-AA arm | mean normalised RF, mis-oriented arm | excess normalised RF | SEM of excess | excess Kendall-Colijn (generations) | excess TMRCA rank correlation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (at a mis-oriented site) | 2,559 | 0.37059 | 0.38670 | +0.01611 | 0.00137 | +1.998e+05 | +0.04721 |
| (0, 100] | 1,395 | 0.35468 | 0.36485 | +0.01018 | 0.00166 | +1.278e+05 | +0.02233 |
| (100, 300] | 2,582 | 0.36083 | 0.36970 | +0.00886 | 0.00118 | +7.984e+04 | +0.01421 |
| (300, 700] | 4,600 | 0.35940 | 0.36721 | +0.00781 | 0.00086 | +4.09e+04 | +0.01575 |
| (700, 1500] | 7,751 | 0.36515 | 0.37137 | +0.00623 | 0.00064 | +2.49e+04 | +0.01487 |
| > 1500 | 32,286 | 0.37432 | 0.37711 | +0.00279 | 0.00025 | +6259 | +0.00608 |
| overall (all shared sites) | 51,173 | 0.37019 | 0.37512 | +0.00494 | 0.00022 | +2.89e+04 | +0.01098 |

## tsinfer / random5, binned by mis-oriented sites in the local tree interval

| bin | sites | mean normalised RF, true-AA arm | mean normalised RF, mis-oriented arm | excess normalised RF | SEM of excess | excess Kendall-Colijn (generations) | excess TMRCA rank correlation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 mis-oriented sites in the interval | 38,394 | 0.37110 | 0.37443 | +0.00333 | 0.00024 | +9195 | +0.00743 |
| exactly 1 | 10,604 | 0.36779 | 0.37709 | +0.00930 | 0.00058 | +8.372e+04 | +0.02194 |
| exactly 2 | 1,917 | 0.37057 | 0.38437 | +0.01379 | 0.00139 | +1.193e+05 | +0.02336 |
| exactly 3 | 232 | 0.32950 | 0.32543 | -0.00407 | 0.00349 | +9400 | -0.02372 |
| 4 to 6 | 26 | 0.32906 | 0.35470 | +0.02564 | 0.00509 | +2.759e+05 | -0.00382 |
| more than 6 | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| overall (all shared sites) | 51,173 | 0.37019 | 0.37512 | +0.00494 | 0.00022 | +2.89e+04 | +0.01098 |

## tsinfer / freq_biased5, binned by bp to the nearest mis-oriented site

| bin | sites | mean normalised RF, true-AA arm | mean normalised RF, mis-oriented arm | excess normalised RF | SEM of excess | excess Kendall-Colijn (generations) | excess TMRCA rank correlation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (at a mis-oriented site) | 2,573 | 0.35633 | 0.37515 | +0.01882 | 0.00129 | +1.073e+05 | +0.06331 |
| (0, 100] | 1,388 | 0.35010 | 0.36289 | +0.01279 | 0.00164 | +6.177e+04 | +0.03088 |
| (100, 300] | 2,683 | 0.35049 | 0.36045 | +0.00996 | 0.00111 | +3.912e+04 | +0.02767 |
| (300, 700] | 4,789 | 0.36191 | 0.37014 | +0.00824 | 0.00079 | +3.958e+04 | +0.02628 |
| (700, 1500] | 7,772 | 0.36486 | 0.37172 | +0.00686 | 0.00060 | +1.084e+04 | +0.01477 |
| > 1500 | 31,968 | 0.37636 | 0.37938 | +0.00302 | 0.00024 | +1239 | +0.00437 |
| overall (all shared sites) | 51,173 | 0.37019 | 0.37570 | +0.00551 | 0.00021 | +1.524e+04 | +0.01350 |

## tsinfer / freq_biased5, binned by mis-oriented sites in the local tree interval

| bin | sites | mean normalised RF, true-AA arm | mean normalised RF, mis-oriented arm | excess normalised RF | SEM of excess | excess Kendall-Colijn (generations) | excess TMRCA rank correlation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 mis-oriented sites in the interval | 38,891 | 0.37347 | 0.37719 | +0.00372 | 0.00023 | +3089 | +0.00534 |
| exactly 1 | 10,132 | 0.36137 | 0.37222 | +0.01085 | 0.00057 | +4.919e+04 | +0.03346 |
| exactly 2 | 1,689 | 0.35746 | 0.36978 | +0.01232 | 0.00140 | +9.263e+04 | +0.04766 |
| exactly 3 | 297 | 0.33651 | 0.33240 | -0.00412 | 0.00247 | -4.739e+04 | +0.03315 |
| 4 to 6 | 164 | 0.32673 | 0.37551 | +0.04878 | 0.00581 | +1.164e+05 | +0.08847 |
| more than 6 | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| overall (all shared sites) | 51,173 | 0.37019 | 0.37570 | +0.00551 | 0.00021 | +1.524e+04 | +0.01350 |

## tsinfer / fixed_tree_n1, binned by bp to the nearest mis-oriented site

| bin | sites | mean normalised RF, true-AA arm | mean normalised RF, mis-oriented arm | excess normalised RF | SEM of excess | excess Kendall-Colijn (generations) | excess TMRCA rank correlation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (at a mis-oriented site) | 146 | 0.37005 | 0.39155 | +0.02150 | 0.00443 | +1.395e+05 | +0.03872 |
| (0, 100] | 84 | 0.36276 | 0.37070 | +0.00794 | 0.00458 | +3.858e+04 | +0.02045 |
| (100, 300] | 147 | 0.36867 | 0.38076 | +0.01209 | 0.00403 | +9.799e+04 | +0.02589 |
| (300, 700] | 314 | 0.37182 | 0.37854 | +0.00672 | 0.00266 | +5.477e+04 | +0.01688 |
| (700, 1500] | 591 | 0.36703 | 0.37784 | +0.01081 | 0.00166 | +1.889e+04 | +0.01995 |
| > 1500 | 49,891 | 0.37023 | 0.37096 | +0.00073 | 0.00009 | -618.8 | -0.00042 |
| overall (all shared sites) | 51,173 | 0.37019 | 0.37117 | +0.00099 | 0.00010 | +693.9 | +0.00017 |

## tsinfer / fixed_tree_n1, binned by mis-oriented sites in the local tree interval

| bin | sites | mean normalised RF, true-AA arm | mean normalised RF, mis-oriented arm | excess normalised RF | SEM of excess | excess Kendall-Colijn (generations) | excess TMRCA rank correlation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 mis-oriented sites in the interval | 50,365 | 0.37017 | 0.37096 | +0.00079 | 0.00009 | +18.03 | -0.00023 |
| exactly 1 | 774 | 0.37321 | 0.38620 | +0.01299 | 0.00157 | +5.117e+04 | +0.02621 |
| exactly 2 | 34 | 0.32190 | 0.33905 | +0.01716 | 0.00878 | -1.473e+05 | -0.08143 |
| exactly 3 | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| 4 to 6 | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| more than 6 | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| overall (all shared sites) | 51,173 | 0.37019 | 0.37117 | +0.00099 | 0.00010 | +693.9 | +0.00017 |

## tsinfer / fixed_tree_n3, binned by bp to the nearest mis-oriented site

| bin | sites | mean normalised RF, true-AA arm | mean normalised RF, mis-oriented arm | excess normalised RF | SEM of excess | excess Kendall-Colijn (generations) | excess TMRCA rank correlation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (at a mis-oriented site) | 119 | 0.36158 | 0.38352 | +0.02194 | 0.00490 | +1.104e+05 | +0.06041 |
| (0, 100] | 74 | 0.35323 | 0.36374 | +0.01051 | 0.00392 | +3681 | +0.02287 |
| (100, 300] | 117 | 0.36515 | 0.38105 | +0.01591 | 0.00501 | +1.118e+05 | +0.04058 |
| (300, 700] | 259 | 0.36583 | 0.37280 | +0.00697 | 0.00288 | +7.048e+04 | +0.02516 |
| (700, 1500] | 490 | 0.36400 | 0.37557 | +0.01156 | 0.00170 | +2.621e+04 | +0.01989 |
| > 1500 | 50,114 | 0.37033 | 0.37150 | +0.00117 | 0.00010 | +2740 | +0.00330 |
| overall (all shared sites) | 51,173 | 0.37019 | 0.37158 | +0.00140 | 0.00010 | +3809 | +0.00381 |

## tsinfer / fixed_tree_n3, binned by mis-oriented sites in the local tree interval

| bin | sites | mean normalised RF, true-AA arm | mean normalised RF, mis-oriented arm | excess normalised RF | SEM of excess | excess Kendall-Colijn (generations) | excess TMRCA rank correlation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 mis-oriented sites in the interval | 50,517 | 0.37039 | 0.37165 | +0.00125 | 0.00010 | +3248 | +0.00345 |
| exactly 1 | 639 | 0.35233 | 0.36541 | +0.01308 | 0.00195 | +4.891e+04 | +0.03575 |
| exactly 2 | 17 | 0.41993 | 0.41176 | -0.00817 | 0.00817 | -2.632e+04 | -0.02489 |
| exactly 3 | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| 4 to 6 | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| more than 6 | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| overall (all shared sites) | 51,173 | 0.37019 | 0.37158 | +0.00140 | 0.00010 | +3809 | +0.00381 |

## relate / major_allele, binned by bp to the nearest mis-oriented site

| bin | sites | mean normalised RF, true-AA arm | mean normalised RF, mis-oriented arm | excess normalised RF | SEM of excess | excess Kendall-Colijn (generations) | excess TMRCA rank correlation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (at a mis-oriented site) | 8,922 | 0.33000 | 0.38677 | +0.05678 | 0.00092 | +2.268e+05 | +0.22202 |
| (0, 100] | 3,870 | 0.33078 | 0.38079 | +0.05001 | 0.00136 | +2.296e+05 | +0.20364 |
| (100, 300] | 6,161 | 0.34044 | 0.38439 | +0.04395 | 0.00110 | +1.843e+05 | +0.18177 |
| (300, 700] | 8,437 | 0.35037 | 0.38949 | +0.03912 | 0.00093 | +1.255e+05 | +0.16397 |
| (700, 1500] | 9,581 | 0.36100 | 0.39050 | +0.02950 | 0.00084 | +6.142e+04 | +0.11673 |
| > 1500 | 14,202 | 0.38489 | 0.39943 | +0.01454 | 0.00061 | +1.385e+04 | +0.04528 |
| overall (all shared sites) | 51,173 | 0.35571 | 0.39069 | +0.03498 | 0.00037 | +1.151e+05 | +0.15081 |

## relate / major_allele, binned by mis-oriented sites in the local tree interval

| bin | sites | mean normalised RF, true-AA arm | mean normalised RF, mis-oriented arm | excess normalised RF | SEM of excess | excess Kendall-Colijn (generations) | excess TMRCA rank correlation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 mis-oriented sites in the interval | 15,816 | 0.37023 | 0.38547 | +0.01524 | 0.00059 | +2.448e+04 | +0.05070 |
| exactly 1 | 13,688 | 0.35768 | 0.39528 | +0.03760 | 0.00071 | +8.183e+04 | +0.14302 |
| exactly 2 | 8,640 | 0.35175 | 0.39572 | +0.04398 | 0.00094 | +1.405e+05 | +0.18615 |
| exactly 3 | 5,136 | 0.33848 | 0.39002 | +0.05154 | 0.00125 | +1.912e+05 | +0.19830 |
| 4 to 6 | 6,109 | 0.33450 | 0.38371 | +0.04921 | 0.00105 | +2.449e+05 | +0.20150 |
| more than 6 | 1,784 | 0.35336 | 0.40321 | +0.04986 | 0.00219 | +3.886e+05 | +0.19381 |
| overall (all shared sites) | 51,173 | 0.35571 | 0.39069 | +0.03498 | 0.00037 | +1.151e+05 | +0.15081 |

## relate / random5, binned by bp to the nearest mis-oriented site

| bin | sites | mean normalised RF, true-AA arm | mean normalised RF, mis-oriented arm | excess normalised RF | SEM of excess | excess Kendall-Colijn (generations) | excess TMRCA rank correlation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (at a mis-oriented site) | 2,559 | 0.35428 | 0.38094 | +0.02666 | 0.00163 | +6.091e+04 | +0.08160 |
| (0, 100] | 1,395 | 0.34178 | 0.35759 | +0.01581 | 0.00190 | +2.88e+04 | +0.03676 |
| (100, 300] | 2,582 | 0.34433 | 0.35988 | +0.01556 | 0.00139 | +1.392e+04 | +0.02990 |
| (300, 700] | 4,600 | 0.34572 | 0.35948 | +0.01376 | 0.00106 | +1.597e+04 | +0.02529 |
| (700, 1500] | 7,751 | 0.35241 | 0.36226 | +0.00985 | 0.00078 | +7684 | +0.01588 |
| > 1500 | 32,286 | 0.35955 | 0.36263 | +0.00308 | 0.00031 | -453.5 | +0.00263 |
| overall (all shared sites) | 51,173 | 0.35571 | 0.36293 | +0.00722 | 0.00027 | +6846 | +0.01401 |

## relate / random5, binned by mis-oriented sites in the local tree interval

| bin | sites | mean normalised RF, true-AA arm | mean normalised RF, mis-oriented arm | excess normalised RF | SEM of excess | excess Kendall-Colijn (generations) | excess TMRCA rank correlation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 mis-oriented sites in the interval | 31,478 | 0.35763 | 0.36098 | +0.00336 | 0.00032 | -593.9 | +0.00124 |
| exactly 1 | 14,395 | 0.35158 | 0.36312 | +0.01154 | 0.00057 | +1.769e+04 | +0.03179 |
| exactly 2 | 4,044 | 0.35790 | 0.37512 | +0.01723 | 0.00117 | +1.853e+04 | +0.03203 |
| exactly 3 | 1,077 | 0.35294 | 0.37635 | +0.02342 | 0.00269 | +3.055e+04 | +0.05016 |
| 4 to 6 | 179 | 0.31844 | 0.33395 | +0.01552 | 0.00474 | +3.642e+04 | +0.04135 |
| more than 6 | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| overall (all shared sites) | 51,173 | 0.35571 | 0.36293 | +0.00722 | 0.00027 | +6846 | +0.01401 |

## relate / freq_biased5, binned by bp to the nearest mis-oriented site

| bin | sites | mean normalised RF, true-AA arm | mean normalised RF, mis-oriented arm | excess normalised RF | SEM of excess | excess Kendall-Colijn (generations) | excess TMRCA rank correlation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (at a mis-oriented site) | 2,573 | 0.33696 | 0.35883 | +0.02187 | 0.00153 | +4.753e+04 | +0.06684 |
| (0, 100] | 1,388 | 0.33205 | 0.34758 | +0.01553 | 0.00192 | +2.393e+04 | +0.03304 |
| (100, 300] | 2,683 | 0.33507 | 0.34623 | +0.01116 | 0.00136 | +2.263e+04 | +0.02736 |
| (300, 700] | 4,789 | 0.34780 | 0.35587 | +0.00807 | 0.00094 | +1.523e+04 | +0.02078 |
| (700, 1500] | 7,772 | 0.35147 | 0.35857 | +0.00711 | 0.00071 | +5260 | +0.01486 |
| > 1500 | 31,968 | 0.36220 | 0.36392 | +0.00172 | 0.00028 | +343.3 | +0.00359 |
| overall (all shared sites) | 51,173 | 0.35571 | 0.36073 | +0.00502 | 0.00025 | +6664 | +0.01328 |

## relate / freq_biased5, binned by mis-oriented sites in the local tree interval

| bin | sites | mean normalised RF, true-AA arm | mean normalised RF, mis-oriented arm | excess normalised RF | SEM of excess | excess Kendall-Colijn (generations) | excess TMRCA rank correlation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 mis-oriented sites in the interval | 31,810 | 0.35957 | 0.36089 | +0.00132 | 0.00028 | +288.9 | +0.00253 |
| exactly 1 | 14,460 | 0.35203 | 0.36100 | +0.00897 | 0.00054 | +1.493e+04 | +0.02573 |
| exactly 2 | 3,651 | 0.34596 | 0.36211 | +0.01614 | 0.00119 | +2.548e+04 | +0.03684 |
| exactly 3 | 924 | 0.33820 | 0.35083 | +0.01263 | 0.00222 | +1.069e+04 | +0.01501 |
| 4 to 6 | 328 | 0.30115 | 0.34502 | +0.04387 | 0.00472 | +3.996e+04 | +0.04355 |
| more than 6 | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| overall (all shared sites) | 51,173 | 0.35571 | 0.36073 | +0.00502 | 0.00025 | +6664 | +0.01328 |

## relate / fixed_tree_n1, binned by bp to the nearest mis-oriented site

| bin | sites | mean normalised RF, true-AA arm | mean normalised RF, mis-oriented arm | excess normalised RF | SEM of excess | excess Kendall-Colijn (generations) | excess TMRCA rank correlation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (at a mis-oriented site) | 146 | 0.36454 | 0.39193 | +0.02740 | 0.00612 | +6.561e+04 | +0.07850 |
| (0, 100] | 84 | 0.34392 | 0.35714 | +0.01323 | 0.00733 | +4.678e+04 | +0.03830 |
| (100, 300] | 147 | 0.34014 | 0.36206 | +0.02192 | 0.00673 | +3.89e+04 | +0.04545 |
| (300, 700] | 314 | 0.34519 | 0.35633 | +0.01115 | 0.00362 | +2.252e+04 | +0.02334 |
| (700, 1500] | 591 | 0.34170 | 0.35157 | +0.00987 | 0.00229 | +2.315e+04 | +0.02306 |
| > 1500 | 49,891 | 0.35598 | 0.35644 | +0.00046 | 0.00009 | -661.3 | +0.00035 |
| overall (all shared sites) | 51,173 | 0.35571 | 0.35650 | +0.00079 | 0.00010 | +136.5 | +0.00116 |

## relate / fixed_tree_n1, binned by mis-oriented sites in the local tree interval

| bin | sites | mean normalised RF, true-AA arm | mean normalised RF, mis-oriented arm | excess normalised RF | SEM of excess | excess Kendall-Colijn (generations) | excess TMRCA rank correlation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 mis-oriented sites in the interval | 49,724 | 0.35566 | 0.35617 | +0.00051 | 0.00009 | -676.9 | +0.00039 |
| exactly 1 | 1,372 | 0.35901 | 0.37002 | +0.01101 | 0.00163 | +2.723e+04 | +0.02709 |
| exactly 2 | 77 | 0.32828 | 0.32973 | +0.00144 | 0.00251 | +4.265e+04 | +0.07788 |
| exactly 3 | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| 4 to 6 | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| more than 6 | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| overall (all shared sites) | 51,173 | 0.35571 | 0.35650 | +0.00079 | 0.00010 | +136.5 | +0.00116 |

## relate / fixed_tree_n3, binned by bp to the nearest mis-oriented site

| bin | sites | mean normalised RF, true-AA arm | mean normalised RF, mis-oriented arm | excess normalised RF | SEM of excess | excess Kendall-Colijn (generations) | excess TMRCA rank correlation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (at a mis-oriented site) | 119 | 0.35341 | 0.38142 | +0.02801 | 0.00663 | +5.574e+04 | +0.05520 |
| (0, 100] | 74 | 0.32733 | 0.34384 | +0.01652 | 0.00791 | +3.638e+04 | +0.03265 |
| (100, 300] | 117 | 0.33428 | 0.36230 | +0.02802 | 0.00700 | +2.87e+04 | +0.04391 |
| (300, 700] | 259 | 0.34148 | 0.35285 | +0.01137 | 0.00365 | +2.774e+04 | +0.01306 |
| (700, 1500] | 490 | 0.33662 | 0.34864 | +0.01202 | 0.00227 | +2.719e+04 | +0.00459 |
| > 1500 | 50,114 | 0.35607 | 0.35611 | +0.00004 | 0.00008 | +49.89 | +0.00097 |
| overall (all shared sites) | 51,173 | 0.35571 | 0.35608 | +0.00037 | 0.00009 | +697.5 | +0.00135 |

## relate / fixed_tree_n3, binned by mis-oriented sites in the local tree interval

| bin | sites | mean normalised RF, true-AA arm | mean normalised RF, mis-oriented arm | excess normalised RF | SEM of excess | excess Kendall-Colijn (generations) | excess TMRCA rank correlation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 mis-oriented sites in the interval | 49,981 | 0.35573 | 0.35587 | +0.00013 | 0.00008 | +324.5 | +0.00115 |
| exactly 1 | 1,151 | 0.35534 | 0.36620 | +0.01086 | 0.00172 | +1.77e+04 | +0.01251 |
| exactly 2 | 41 | 0.33740 | 0.33062 | -0.00678 | 0.00287 | -2.184e+04 | -0.09127 |
| exactly 3 | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| 4 to 6 | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| more than 6 | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| overall (all shared sites) | 51,173 | 0.35571 | 0.35608 | +0.00037 | 0.00009 | +697.5 | +0.00135 |

