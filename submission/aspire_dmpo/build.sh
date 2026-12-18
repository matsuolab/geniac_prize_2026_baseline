#!/usr/bin/env bash
# Build the ASPIRE DMPO submission image (README.md). Run inside a compute-node job: singularity refuses to build on
# a login node, and the build needs about 100 GB of memory.
#
#   bash build.sh <capx tree> <ASPIRE tree> <Qwen3.8-27B snapshot> <base .sif> <output .sif>
#
#   <capx tree>       an export (no .git) of the competition CaP-X at the commit in README.md
#   <ASPIRE tree>     the ASPIRE checkout patches/aspire/setup.sh sets up
#   <Qwen snapshot>   a local Qwen/Qwen3.8-27B snapshot; the chat template is derived from it, not shipped here
#   <base .sif>       the image the .def starts from (README.md)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "${here}/../.." && pwd)"
capx_tree="$(realpath "$1")"
aspire_tree="$(realpath "$2")"
qwen_snapshot="$(realpath "$3")"
base_image="$(realpath "$4")"
output="$(realpath -m "$5")"
[[ -f "${base_image}" && ! -e "${output}" ]]

stage="$(mktemp -d "${TMPDIR:-/var/tmp}/aspire-dmpo.XXXXXXXX")"
trap 'rm -rf -- "${stage}"' EXIT
export SINGULARITY_TMPDIR="${stage}/tmp"
mkdir -p "${SINGULARITY_TMPDIR}" "${stage}/tree"

cp -a "${capx_tree}/." "${stage}/tree/"
python "${here}/make_tree.py" "${stage}/tree" "${repo}/configs/capx/aspire" \
    "${aspire_tree}/aspire/sim/cap/integrations"
mkdir -p "${stage}/tree/aspire"
cp "${here}/serve-requirements.txt" "${stage}/tree/aspire/"
geniac-baseline template --model-dir "${qwen_snapshot}" --out "${stage}/tree/aspire/qwen38_low_reasoning.jinja"
cp "${here}/entrypoint.sh" "${stage}/tree/entrypoint.sh"
sed "s|{{ BASE_IMAGE }}|${base_image}|" "${here}/agent.def" > "${stage}/tree/build.def"

cd "${stage}/tree"
singularity build --fakeroot "${output}" build.def
sha256sum "${output}"
