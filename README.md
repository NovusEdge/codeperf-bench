# codeperf-bench

Measurement scripts for a benchmark of pairwise program speed prediction: given two programs that solve the same problem, which one runs faster.

Labels come from our own runs: instruction counts under Valgrind cachegrind and pinned wall-clock medians, on fixed toolchains.

This repository holds scripts only. Source programs from Project CodeNet and PIE are downloaded from their original locations at run time and are never committed here, because neither dataset states a licence for redistribution.

Programs, test inputs, labels and predictions never enter this repository, its Actions artifacts or its public logs.
