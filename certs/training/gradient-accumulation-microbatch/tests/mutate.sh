#!/bin/sh
# Test arithmetic defects in disposable sources, bypassing file digests.
set -eu
work=$(mktemp -d build/mutants.XXXXXXXX)
trap 'rm -rf "$work"' EXIT
mkdir "$work/data"
cp data/*.jsonl "$work/data"
py=0
native=0

python_fault() {
    src=verify_$1.py
    sed "$2" "$src" > "$work/$src"
    if cmp -s "$src" "$work/$src"; then
        echo "No substitution in $src" >&2
        exit 1
    fi
    for mode in '-I -B' '-I -O -B' '-I -B -W error'; do
        if $PYTHON $mode "$work/$src" > "$work/log" 2>&1 ||
           ! grep -Fxq "ValueError: $3" "$work/log"; then
            cat "$work/log" >&2
            echo "Missed $src fault for $3" >&2
            exit 1
        fi
    done
    py=$((py + 1))
}

python_fault gradients 's/if label != -100:/if label >= -100:/' 'accepted mutation of tokens'
python_fault gradients 's/Q(c, n) \* v/Q(1, m) * v/' 'weighted mean'
python_fault gradients 's/counts\[b\] - counts\[a\]) \*/counts[a] - counts[b]) */' 'pairwise identity'
python_fault norms 's/dg\[j\] +=/dg[j] =/' 'scale gradient'
python_fault norms 's/v + (u - mu)\*\*2/v/' 'pooled moments'
python_fault edges 's/x \* limit \/ length/x * limit \/ square/' 'clip then reduce'
python_fault edges 's/value + lost/value/' 'forward'

# Compile each defect. A build failure or unrelated crash cannot kill a mutant.
cp native/engine.c native/engine.h "$work/"
$CC $STRICT -c native/reference.c -o "$work/reference.o"
$CC $STRICT -c native/main.c -o "$work/main.o"
c_fault() {
    sed "$1" native/kernel.inc > "$work/kernel.inc"
    $CC $STRICT "$work/engine.c" "$work/main.o" "$work/reference.o" -o "$work/test"
    if "$work/test" > "$work/log" 2>&1 ||
       ! grep -q "^FAIL scalar .* field=$2\$" "$work/log"; then
        cat "$work/log" >&2
        echo "Missed kernel fault for $2" >&2
        exit 1
    fi
    native=$((native + 1))
}

c_fault 's/ADD(total\[j\], sums/SUB(total[j], sums/' sum
c_fault 's/MUL(size, means/MUL(ADD(size, size), means/' weighted
c_fault 's/SUB(MUL(n, naive/ADD(MUL(n, naive/' bias
c_fault 's/ADD(pairs, MUL/SUB(pairs, MUL/' pairs
c_fault 's/ADD(dot, MUL/SUB(dot, MUL/' dot
c_fault 's/NEGATIVE(dot)/NEGATIVE(SUB(zero, dot))/' reversed
c_fault 's/SUB(MUL(SET(DIM), q)/ADD(MUL(SET(DIM), q)/' row
c_fault 's/\[lane\], q);/[lane], s);/' rms
c_fault 's/SUB(x, left)/ADD(x, left)/' group
c_fault 's/SUB(MUL(n2, local_var)/ADD(MUL(n2, local_var)/' delta
echo "source mutations PASS python=$py modes=3 native=$native"
