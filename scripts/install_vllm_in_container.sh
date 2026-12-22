#!/usr/bin/env bash
# Run inside the container created by start_vllm_container.sh.
# Usage: bash /vllm-workspace/vllm-ascend/scripts/install_vllm_in_container.sh

# Keep nounset off while sourcing CANN's environment scripts.
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
set -u

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

# CMake's bundled libcurl may not use the container's trust store by default.
# Honor an explicit CMake CA bundle or reuse the CA bundle configured for curl.
if [[ -z "${CMAKE_TLS_CAINFO:-}" ]]; then
    for ca_bundle in "${CURL_CA_BUNDLE:-}" "${SSL_CERT_FILE:-}" "${REQUESTS_CA_BUNDLE:-}" \
        /etc/pki/tls/certs/ca-bundle.crt /etc/ssl/certs/ca-certificates.crt; do
        if [[ -f "$ca_bundle" && -r "$ca_bundle" ]]; then
            export CMAKE_TLS_CAINFO="$ca_bundle"
            break
        fi
    done
fi

python3 -m pip install 'setuptools>=77.0.3,<81.0.0' 'setuptools-scm>=8' 'setuptools-rust>=1.9.0' 'pybind11>=2.13'
# Keep the image's matched torch/torch-npu/CANN dependencies.
VLLM_TARGET_DEVICE=empty python3 -m pip install --no-deps --no-build-isolation -e /vllm-workspace/vllm
python3 -m pip install --no-deps --no-build-isolation -e "$repo_root"
# Optional KVAF operators: bash scripts/install_kvip.sh (builds external KVIP and KVAF).
# Optional DeepGEMM MegaMoe operators: bash scripts/install_dg_megamoe.sh (builds external DeepGEMM-Ascend; needed for VLLM_ASCEND_ENABLE_DG_MEGAMOE=1).

echo 'Editable vLLM and vLLM-Ascend installation complete.'
