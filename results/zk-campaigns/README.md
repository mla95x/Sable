# zk-Sable measurement logs

The logs, step records, job scripts and table-extraction scripts behind the numbers in the zk-Sable paper.
Proofs, caches and model files are not included (size); every directory keeps the hashes of the artifacts it
produced so that a re-run can be compared byte for byte.

| directory | contents |
|---|---|
| `q16/` | Main proofs and recursion measurements: per-configuration logs of the main-proof and recursion runs (two runs per configuration), the queue script, step records (`progress`, `state`) and the table scripts under `paper/`. |
| `q17/` | Timed pipeline runs with per-step traces (`e2e/`), accuracy of the integerized models against BF16 (`acc/`, `acc_glm/`, `val/`) and long-context perplexity (`ppl/`); `README.md` there describes each job. |
| `q18/` | Setup checks of the released code (writer uniqueness, read counts, table-lookup bounds at key generation) at all twelve configurations, with byte-identity checks against `q16`; `glm/` holds the same checks for GLM. |
| `validation/` | Byte-identity and key-independence tests: `keyind/` (keys and recursion data derived from one statement verify a proof built from random inputs), `zklkeep/` (final-layer kept-entry check, proofs byte-identical to the earlier code), `k8-qwen/` (setup checks on the Qwen pipeline, proof bytes unchanged). |
| `glm/` | GLM-5.3-Flash measurements: benchmark summaries (`results.md`, `results_warm.md` and the scripts `tables2.py`, `tables3.py` that generate them), accuracy (`accuracy_paired.md`, `accuracy_recheck/`), ablations (`once/`), lock-step round counts (`lockstep/`), operation counts and the fault-injection harness tables (`harness/`). Summary files only; the raw GLM logs are not included. |
| `acc/` | Accuracy of the integerized Qwen2.5-32B model (WikiText-2 perplexity, MMLU, GSM8K). |
| `timing/` | Re-runs of two main-proof timing outliers with per-proof system statistics. |
| `wreuse/` | Decode reuse at 1x4K for each model: proof bytes with and without reusing the cached decode. |
| `handover.log` | Timeline of the queue hand-overs between the campaigns. |
| `release_bundle.sh` | The script that copied these files from the measurement machine. |

Paths in all text files are replaced by placeholders: `<home>` for the home directory, `<user>` for user names,
`<mnt>` for mount points and `<tmp>` for a temporary working directory. Binary files (`.npz`, `.pkl`) are unchanged.
Commit identifiers that appear in the logs refer to the development history and identify the code version a run used.
