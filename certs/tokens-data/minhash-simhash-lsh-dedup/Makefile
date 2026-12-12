export OMP_NUM_THREADS := 1
PYTHON ?= python3
STRICT := $(PYTHON) -I -B -W error

.PHONY: check certificates mutations native bench regenerate clean
.NOTPARALLEL:
check: certificates mutations native bench

certificates:
	$(PYTHON) -I -B generate.py
	$(PYTHON) -I -B verify.py
	$(PYTHON) -I -O -B generate.py
	$(PYTHON) -I -O -B verify.py
	$(STRICT) generate.py
	$(STRICT) verify.py
	sha256sum -c SHA256SUMS

mutations:
	$(STRICT) tests/mutate.py

native:
	$(MAKE) -C native test sanitise mutate library
	$(STRICT) tests/bridge.py

bench:
	$(MAKE) -C native bench

regenerate:
	$(STRICT) generate.py --write
	$(STRICT) verify.py

clean:
	$(MAKE) -C native clean
