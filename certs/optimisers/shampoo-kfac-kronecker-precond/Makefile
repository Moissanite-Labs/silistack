export OMP_NUM_THREADS := 1
export LC_ALL := C
export ASAN_OPTIONS := detect_leaks=1:halt_on_error=1
export UBSAN_OPTIONS := halt_on_error=1
PYTHON := python3

.NOTPARALLEL:
.PHONY: check verify native bench regen clean

check: verify native

# Each run reads the tables, checks the mathematics, tests mutations and
# runs the generator in the same isolated interpreter for a byte comparison.
verify:
	$(PYTHON) -I -B verify.py
	$(PYTHON) -I -O -B verify.py
	$(PYTHON) -I -B -W error verify.py
	sha256sum -c SHA256SUMS

native:
	$(MAKE) -C native check
	$(PYTHON) -I -B -W error crosscheck.py

bench:
	$(MAKE) -C native build/engine
	./native/build/engine --bench

regen:
	$(PYTHON) -I -B -W error generate.py --write
	$(PYTHON) -I -B -W error verify.py

clean:
	$(MAKE) -C native clean
