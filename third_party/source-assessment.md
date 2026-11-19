# Reference implementation assessment

This assessment records the basis for applying Apache-2.0 to the project's implementation while retaining source-specific attribution. It covers the distributed files and the identified references.

## FiLM conditioning

The published mechanism is feature-wise affine conditioning. The project applies it in [entity_sharing.py](../src/runoff_response/entity_sharing.py): an ordered known-basin identity maps to an eight-dimensional embedding; a zero-initialized linear map produces bounded scale and shift adjustments to the existing 32-dimensional historical representation. Its basin validation, initialization, endpoint construction, and model specification follow the project's runoff interface.

The inspected author sources are [filmed_net.py](https://github.com/ethanjperez/film/blob/fe43ddf8a22b339dcca2efa07091ce9d498955cf/vr/models/filmed_net.py) and [film_gen.py](https://github.com/ethanjperez/film/blob/fe43ddf8a22b339dcca2efa07091ce9d498955cf/vr/models/film_gen.py), at commit `fe43ddf8a22b339dcca2efa07091ce9d498955cf`. Their hashes match the previously recorded sources. The former broadcasts gamma and beta over visual feature maps; the latter encodes question tokens and generates modulation parameters for visual modules.

The comparison found no identical nontrivial function or class. Detailed token comparisons are recorded in [reviewed-code-identities.json](reviewed-code-identities.json). These comparisons and the distinct task interfaces support the assessment, but do not establish the full development history.

The distribution treats the project module as an implementation of the published mechanism and retains the paper attribution. The author's visual-network and question-encoder program files are not included. Their [CC BY-NC 4.0 license text](licenses/FiLM-CC-BY-NC-4.0.txt) is retained as a reference notice, with no claim to relicense that upstream code.

## Permissively licensed references

| Reference | Project relationship | Retained notice |
| --- | --- | --- |
| Google Research TiDE, commit `0eebfd403ba438bfd14cb70b9b24a7745c997083` | Residual history blocks and endpoint-specific PyTorch TiDE adaptation | [Apache-2.0](licenses/Google-Research-Apache-2.0.txt); source-version copyright and adaptation notes in NOTICE and the two relevant modules |
| NeuralHydrology, commit `9528d1d13eb82c9f038ee489d43784bc7aeb08cc` | Mixture-density heads and likelihood, and forecast-state handoff reference | [2021 BSD-3-Clause](licenses/NeuralHydrology-2021-BSD-3-Clause.txt) |
| NeuralHydrology, commit `9626578d6013aa08864caf29d9520321cdcafc24` | Earlier LSTM initialization reference | [2020 BSD-3-Clause](licenses/NeuralHydrology-2020-BSD-3-Clause.txt) |

The project preserves these notices and identifies its changed interfaces and numerical choices in [the attribution guide](README.md). Separately installed third-party dependencies retain their package licenses. Provider metadata and manuscript PDFs are outside the project's source-code license scope, as described in [licensing](../docs/licensing.md).

[reviewed-code-identities.json](reviewed-code-identities.json) records the inspected project files, their prior review identities, and the current identities after notice additions. All paths in that record are repository-relative.
