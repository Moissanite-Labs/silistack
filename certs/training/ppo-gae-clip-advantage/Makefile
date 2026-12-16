export OMP_NUM_THREADS := 1
PYTHON = python3
ISOLATED = $(PYTHON) -I -B

.PHONY: check proofs regenerate native crosscheck benchmark clean

# Time the warm kernels only after the other checks, even with a parallel build.
check: proofs native
	$(ISOLATED) -W error crosscheck.py
	$(MAKE) -C native benchmark

proofs:
	$(PYTHON) -I -B generate.py
	$(PYTHON) -I -B verify.py
	$(PYTHON) -I -O -B generate.py
	$(PYTHON) -I -O -B verify.py
	$(PYTHON) -I -B -W error generate.py
	$(PYTHON) -I -B -W error verify.py
	$(ISOLATED) -W error mutations.py

regenerate:
	$(ISOLATED) -W error generate.py --write

native:
	$(MAKE) -C native verify sanitise mutants bridge

crosscheck:
	$(MAKE) -C native bridge
	$(ISOLATED) -W error crosscheck.py

benchmark:
	$(MAKE) -C native benchmark

clean:
	rm -rf build
