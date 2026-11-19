# Data attribution

This notice describes the seven lightweight files in `experiments/recipe/layout/`, totaling 26,754 bytes. Raw flow and weather arrays remain external inputs described by the source recipe. The attribution statements below retain the verified provider sources and transformations.

## CAMELS-US

The source is [CAMELS: Catchment Attributes and MEteorology for Large-sample Studies, Zenodo record 15529996](https://zenodo.org/records/15529996). The archived record identifies version 1.2 and [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). Its creators are Andrew J. Newman, Kevin Sampson, Martyn Clark, A. Bock, Roland Viger, D. Blodgett, Nans Addor, and M. Mizukami. The attribute-file readme separately identifies attribute version 2.0.

The hydrometeorological time series are credited to Newman, Sampson, Clark, Bock, Viger, and Blodgett, UCAR/NCAR, [doi:10.5065/D6MW2F4D](https://doi.org/10.5065/D6MW2F4D). Catchment attributes are credited to Addor, Newman, Mizukami, and Clark, UCAR/NCAR, [doi:10.5065/D6G73C3Q](https://doi.org/10.5065/D6G73C3Q). Related papers are:

- Newman et al. (2015). Development of a large-sample watershed-scale hydrometeorological dataset for the contiguous USA: dataset characteristics and assessment of regional variability in hydrologic model performance. [doi:10.5194/hess-19-209-2015](https://doi.org/10.5194/hess-19-209-2015).
- Addor et al. (2017). The CAMELS data set: catchment attributes and meteorology for large-sample studies. [doi:10.5194/hess-21-5293-2017](https://doi.org/10.5194/hess-21-5293-2017).

`metadata/site-attributes.json` is a project-created subset and JSON representation of the provider's `camels_topo.txt` and `camels_name.txt`. It retains the original fields for the 60 study basins and records their HUC identifiers, fixed order and provenance. The original topographic field values have not been altered. This transformation does not imply endorsement by the data providers.

## Caravan MultiMet and CHIRPS-GEFS

The weather source is Guy Shalev and Frederik Kratzert, [Caravan MultiMet (Part 2, Forecasts): Extending Caravan with Multiple Weather Nowcasts and Forecasts, version 1.1](https://doi.org/10.5281/zenodo.14196772). That fixed record specifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The CHIRPS-GEFS source is separately identified by the provider's [product page](https://www.chc.ucsb.edu/data/chirps-gefs), [data DOI](https://doi.org/10.15780/G2PH2M), and Harrison et al. (2022), Advancing early warning capabilities with CHIRPS-compatible NCEP GEFS precipitation forecasts, [doi:10.1038/s41597-022-01468-2](https://doi.org/10.1038/s41597-022-01468-2).

`metadata/weather.zmetadata.json` is an unchanged copy of the public [MultiMet v1.1 CHIRPS-GEFS metadata](https://storage.googleapis.com/caravan-multimet/v1.1/CHIRPS_GEFS/timeseries.zarr/.zmetadata). Its original license statement is retained verbatim:

> CHIRPS-GEFS is in the public domain, as registered with Creative Commons, and is under a Creative Commons Attribution 4.0 International License. To the extent possible under the law, Marty Landsfeld has waived all copyright and related or neighboring rights to CHIRPS-GEFS. This work is published from: the United States.

Its citation field also states that the upstream data were accessed in February 2024. This is the upstream statement, not a date of access by this study. The metadata identifies product version 1.1 and a release date of 18 November 2024.

`weather/coordinate-audit.json` is a project-created identity record derived from the stored acquisition audit. Paths were relocated for portability; the six coordinate sources retain their URLs, sizes and SHA-256 values. The four `weather/chunks/{17,18,19,21}.0.0.fetch.json` files similarly retain block URLs, sizes and SHA-256 values from the recorded acquisition. They are expected-identity recipes, not evidence of a new download. No coordinate or weather arrays are embedded in those identity records.

The archived record's CC BY 4.0 designation, the original CHIRPS-GEFS statement, source links, citations and the above transformation descriptions should travel with these files. Dataset terms do not select the project's source-code license. The experiment uses the retrospectively corrected mean weather product described in the study; this attribution notice does not change its information conditions or establish operational forecast performance.
