#!/usr/bin/env bash
# Build the ASPIRE DMPO submission image, v0.2 (README.md). Run inside a compute-node job: singularity refuses to
# build on a login node.
#
#   bash build.sh <capx tree> <ASPIRE tree> <v0.1 .sif> <output .sif>
#
#   <capx tree>    an export (no .git) of geniac_prize_2026_code at the commit in README.md
#   <ASPIRE tree>  the ASPIRE checkout patches/aspire/setup.sh sets up
#   <v0.1 .sif>    the v0.1 image (README.md); the model server, the third-party checkouts and the chat template
#                  come from it
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "${here}/../.." && pwd)"
capx_tree="$(realpath "$1")"
aspire_tree="$(realpath "$2")"
base_image="$(realpath "$3")"
output="$(realpath -m "$4")"
[[ -f "${base_image}" && ! -e "${output}" ]]

stage="$(mktemp -d "${TMPDIR:-/var/tmp}/aspire-dmpo.XXXXXXXX")"
trap 'rm -rf -- "${stage}"' EXIT
export SINGULARITY_TMPDIR="${stage}/tmp"
mkdir -p "${SINGULARITY_TMPDIR}" "${stage}/tree"

cp -a "${capx_tree}/." "${stage}/tree/"
python3 "${here}/make_tree.py" "${stage}/tree" "${repo}/configs/capx/aspire" \
    "${aspire_tree}/aspire/sim/cap/integrations"
cp "${here}/entrypoint.sh" "${stage}/tree/entrypoint.sh"
sed "s|{{ BASE_IMAGE }}|${base_image}|" "${here}/agent.def" > "${stage}/tree/build.def"

cd "${stage}/tree"
singularity build --fakeroot "${output}" build.def
sha256sum "${output}"
