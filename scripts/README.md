# Repository commands

Run these scripts from the repository root.

| Command | Purpose | Numerical dependencies |
| --- | --- | --- |
| `python -I -B scripts/verify_repository.py` | Verify file identities, saved evidence, local links, and text portability | None |
| `python -I -B scripts/verify_repository.py --pdf` | Also inspect PDF text, metadata, links, and attachments | None; requires Poppler tools on `PATH` |
| `python -I -B scripts/summarize_results.py` | Print the main NMSE reductions from saved scores | None |
| `python -I -B scripts/prepare_data.py describe` | Show the fixed data and transfer scope | None |
| `python -B scripts/prepare_data.py verify --raw-root ../runoff-data` | Check the 137 input files | None |
| `python -B scripts/prepare_data.py fetch --raw-root ../runoff-data` | Explicitly fetch missing public inputs | None |
| `python -B scripts/prepare_run.py --raw-root ../runoff-data --output ../runoff-plan` | Prepare and inspect the complete plan | Recorded experiment environment |
| `python -B scripts/run_checks.py` | Run artificial-data correctness checks | Recorded experiment environment |

Every data action and the run initializer has `--help`. Planning alone does not start training. See [reproduction](../docs/reproduction.md) for explicit execution and [data preparation](../docs/data.md) for network and checksum behavior.

[rebuild_historical.py](rebuild_historical.py) reconstructs the historical baseline within the generated experiment.
