# fAIr-models model folder

`seagrass_convnextv2_upernet/` is a copy of the seagrass model folder from the fAIr-models pull request
[hotosm/fAIr-models#121](https://github.com/hotosm/fAIr-models/pull/121), branch `model/seagrass-convnextv2-upernet`,
commit `7c954366b9f7a0adda9bead43234d2a5e5669156`. It is kept here so the team's work sits in one repository.

The pull request is the source of truth: make changes there and copy them here. The folder installs its model code
from the `ss-hot` package in `src/ss_hot` of this repository, pinned to a release tag in its `Dockerfile`. Its files are
meant to run inside fAIr-models, not from this repository, and its tests are not part of this repository's test suite.
