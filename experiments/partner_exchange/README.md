# Partner exchange

These sources implement the later 60-basin partner-dependence diagnostic.
They require a completed full run and externally locked control inputs. No
large numerical payloads are bundled here.

See [the guide](../../docs/partner-exchange.md) for the protocol, input check,
execution order and validation limits. Use `python -I -B audit/reproduce.py`
from the repository root for the immediate forecast-free audit.

The two archive modules bind and validate inputs. `refit`, `decode`, `shared`,
`self_control`, `order_check`, `cross`, `compare`, `controls`, `contrasts` and
`exchange_bound` implement the original analysis sequence. `gate` supplies the
fixed evaluation helpers. `tables` regenerates LaTeX only after results exist.
All new outputs go to `RUNOFF_OUTPUT`, not the original experiment.
