# Offline reproduction

## Inspecting the public results

Use a Linux checkout, Python 3.12 with NumPy 2.5.5, Git, Bash and the usual file utilities. Choose a local interpreter with the dependencies already installed. No environment bootstrap contacts the network.

```sh
make audit PYTHON=python3
```

This verifies every listed checksum, creates three temporary copies containing only tracked files, and compares the entire audit output byte for byte under isolated, optimized and warnings-as-errors execution. The semantic mutation pass alters evidence in memory. The native auditor checks the recorded C mutation results against the mutation inventory. Re-executing the C faults themselves requires the private assets below. The public audit verifies the submitted records and arithmetic. Hashes do not establish independent model execution.

## Running the study from local inputs

Use a fresh work directory with the source files and no prior result records, registration or derived streams. Preserve the original checkout. For example, export only the source into a new Git repository and create `cache/` and `results/`. Rebuilding requires GCC, an x86-64 host with the features listed in the [native notes](native/README.md), OpenMP and a NumPy installation exposing the ILP64 OpenBLAS ABI used by [fast.py](fast.py). Use the exact Python/NumPy versions above. Last-bit differences across math libraries can change discrete decisions. The compiled oracle and the numerical cross-check use independent arithmetic paths.

Supply the following files under `cache/` from an existing offline archive. [The manifest](results/inputs.json) records file and token digests. No training text, tokenizer, model, control or token dump is included.

* `model.safetensors` is a BF16 checkpoint with 30 decoder blocks, a tied table and the tensor keys in [common.py](common.py).
* `cal.npy`, `val.npy` and `eval.npy` are 32 by 128 little-endian uint32 arrays. Calibration and validation alternate non-overlapping windows in 64 strata of a 268,271-token source stream. The evaluation array comes from a separate source split. Only identity and overlap checks touch it before registration.
* `p-tuned-64.bin`, `p-small-32.bin`, `q2k.bin` and `int2ws.bin` are the four **frozen prior controls**. They are inputs to this study. Control hashes are mandatory to reproduce the paired comparisons. The grouped controls use the shifted wire at group sizes 64 and 32 after separate calibration distillation. The unrotated INT2 control uses two-bit signed odd levels with one binary32 scale per row. Q2_K uses 84 bytes per padded 256 weights, including per-block minima and scales.

The recorded run reused content-verified calibration artifacts and the four lower-tier input streams. The [rebuild path](low/README.md) constructs them from the original calibration windows and checkpoint. The high tier was fitted here. The following commands operate in the fresh work directory. The pre-test commit is necessary because the test program checks the registered files against Git. The native targets can run independently once the F235 payload exists.

```sh
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
export PYTHON=python3
make inputs palette profiles fit validation
make freeze
git add .
git commit -m "Register frozen candidate bytes and intervention evidence"
make test
make native reports
"$PYTHON" -I -B mutations.py > results/mutations.json
git add .
make sums
git add SHA256SUMS
make audit
```

The oracle supports continuation of an interrupted validation sweep against the same payloads and teacher. The fitting commands refuse to overwrite already fitted mixed files. Test scoring uses exclusive creation of the results directory before opening the windows for inference. A repeated invocation fails closed. Neither report generation nor auditing evaluates a model.

## Model accounting and memory

The file API supplies the fixed architecture and codec family. A mixed file contains its 210 tier tags, codewords and scales. Stored program constants are shared by all checkpoints. No checkpoints, dense reference copies, KV state or work buffers enter the projection rate. The total column also includes the unchanged FP32 shared parameters. The peak values in the JSON are Linux process high-water marks in KiB, including interpreter and libraries. They are distinct from total system or page-cache usage. The profile replays layers from disk, the validation workers share the tied table and expand one block per worker, and calibration backpropagation reconstructs weights per multiplication.
