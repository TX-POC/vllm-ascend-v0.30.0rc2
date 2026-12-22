#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# The PD SDK extends the colocated release with checked HBM READ/WRITE and parallel Pull.
kvaf_repository=https://github.com/TX-POC/KVAF-Develop.git
kvaf_revision=5d3efdf3ff6fb9ab6a4d70164a92b3398cae51d2
kvip_repository=https://github.com/TX-POC/KVAF-KVIP.git
kvip_revision=fa6bf1d10d41fdb9d383bc83b80523c2ed683d83
kvip_release_revision=$kvip_revision
kvaf_release_revision=ae2c773ffbcff2e98d9113a92b2696157c237286
# Only explicit installations of this older PD pair need the compatibility patches.
legacy_kvip_revision=d6cfd392f722dd3f96ef6e05175f503aac511dbb
legacy_kvaf_revision=2442347201c6dd659d79df9eaf165a329927add6
