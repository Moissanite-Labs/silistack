override export OMP_NUM_THREADS := 1
PYTHON ?= python3

.NOTPARALLEL:
.PHONY: check proofs mutations regenerate native-check bench clean

check: proofs mutations native-check

proofs:
	$(PYTHON) -I -B certificates.py
	$(PYTHON) -I -O -B certificates.py
	$(PYTHON) -I -B -W error certificates.py
	sha256sum --strict --check SHA256SUMS

mutations:
	$(PYTHON) -I -B -W error certificates.py --mutate

regenerate:
	$(PYTHON) -I -B -W error certificates.py --write

native-check:
	$(MAKE) -C native check
	$(PYTHON) -I -B -W error tests/replay.py

bench:
	$(MAKE) -C native bench

clean:
	$(MAKE) -C native clean
