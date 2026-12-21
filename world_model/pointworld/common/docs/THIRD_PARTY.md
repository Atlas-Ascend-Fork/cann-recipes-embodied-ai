# Source and license notices

- **PointWorld:** NVIDIA Corporation and affiliates, Apache-2.0. The patches keep
  original file headers. The released loss/metric definitions and scene sampler
  are the reference for the adapters. See [LICENSE](LICENSE).
- **Point Transformer V3 / Sonata:** the released PointWorld PTv3 notices and
  authorship remain in the patched files.
- **DINOv3:** Meta Platforms and affiliates, DINOv3 License Agreement. The local
  patch preserves its headers.
- **Ascend DrivingSDK:** the prepared PointWorld checkout uses the Hilbert encoder
  from the pinned SDK's public PTv3 patch. The installed SDK provides sparse
  convolution and scatter operators.
- **O-CNN Morton lookup tables:** Peng-Shuai Wang, MIT. The recipe calls the
  released table in PointWorld's `ptv3/serialization/z_order.py`.

Revisions and source roles are recorded in `sources.lock.json`; numerical checks
do not replace source attribution or change the model checkpoint's license.
The [repository's third-party notice](../../../../Third_Party_Open_Source_Software_Notice)
contains the PTv3, DINOv3 and DrivingSDK license texts.
