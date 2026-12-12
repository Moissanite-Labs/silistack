export OMP_NUM_THREADS := 1
PYTHON := python3

.PHONY: check python-check native-check bench regenerate clean
check: python-check native-check
	$(MAKE) -C native bench

python-check:
	$(PYTHON) -I -B -W error generate.py
	$(PYTHON) -I -B verify.py
	$(PYTHON) -I -O -B verify.py
	$(PYTHON) -I -B -W error verify.py

native-check:
	$(MAKE) -C native check

bench:
	$(MAKE) -C native bench

regenerate:
	$(PYTHON) -I -B -W error generate.py --write

clean:
	$(MAKE) -C native clean
