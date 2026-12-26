#!/usr/bin/env bash
# Checks the recall in a benchmark harness's CSV, read from stdin, for siftsmall at ef 10 and 64
# (M = 16, efConstruction = 200, k = 10):
#
#     build/release/bench/vecdex_eval data/siftsmall siftsmall --ef 10,64 | scripts/check_recall.sh
#
# vecdex and hnswlib reach 0.93 to 0.94 at ef = 10 and 0.997 at ef = 64. A harness that computes
# recall wrongly would misreport every published number, so ef = 10 has an upper limit as well: a
# threshold that is too loose counts wrong results as right.
set -euo pipefail

awk -F, '
    { print }
    NR == 1 { for (i = 1; i <= NF; i++) column[$i] = i; next }
    {
        ef = $column["ef"]
        low = ef == 10 ? 0.90 : 0.99
        high = ef == 10 ? 0.97 : 1
        for (name in wanted) {
            # The pattern rejects nan, which would pass both comparisons in some versions of awk.
            if (!(name in column) || $column[name] !~ /^[01][.][0-9]+$/ ||
                $column[name] < low || $column[name] > high) {
                printf "%s at ef = %s: want %s to %s\n", name, ef, low, high > "/dev/stderr"
                bad = 1
            }
        }
        seen[ef]++
    }
    BEGIN { wanted["recall"]; wanted["recall_dist"] }
    END {
        if (seen[10] != 1 || seen[64] != 1) {
            print "expected one row for ef = 10 and one for ef = 64" > "/dev/stderr"
            bad = 1
        }
        exit bad
    }
'
