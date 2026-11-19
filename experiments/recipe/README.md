# Fixed 60-basin recipe

These files define the inputs and scientific design for the current paper.

| File | Role |
| --- | --- |
| [file-manifest.json](file-manifest.json) | Required paths, 60 basin IDs, URLs, sizes, hashes, and ZIP-member ranges |
| [public-sources.json](public-sources.json) | Source identities used by the input reconstruction |
| [input-contract.json](input-contract.json) | Units, 128-day history, delays, leads, and forecast calendars |
| [input-settings.example.json](input-settings.example.json) | Initial historical-baseline reconstruction settings |
| [provenance/scientific-design.json](provenance/scientific-design.json) | Full frozen programme and statistical settings |
| [provenance/reservation.json](provenance/reservation.json) | Original basin reservation and ordering |
| [provenance/effective-cohort.json](provenance/effective-cohort.json) | The 60 basins that passed the early-data rules |
| [timing-reference.json](timing-reference.json) | Historical planning estimate, distinct from measured full replay time |
| [layout/](layout) | Seven attributed metadata and identity files copied into a raw directory |

The original records retain their timestamps and research-source identifiers. The initializer binds paths for a new reproduction; it does not reinterpret an original early-only reservation as a new unseen cohort. Follow [data preparation](../../docs/data.md) and [reproduction](../../docs/reproduction.md).
