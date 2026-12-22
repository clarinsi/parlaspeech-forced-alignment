#!/usr/bin/env bash
# setup_env_cpu.sh — create the `mfa` CPU environment from the pinned YAML.
#
# Usage:
#   bash prereqs/0_env_setup/setup_env_cpu.sh          # create the env if it doesn't exist
#   bash prereqs/0_env_setup/setup_env_cpu.sh --force  # remove and recreate
#
# The source of truth is `mfa_cpu.yaml` next to this script. MFA 3.x alignment
# is CPU-only (HMM + Kaldi internals); parallelism is handled per-command via
# `mfa <sub> -j N`. There is no GPU variant until we reach the optional neural
# aligner phase. Auto-detects mamba > micromamba > ${MAMBA_EXE}.

set -euo pipefail

ENV_NAME="mfa"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
YAML="${HERE}/mfa_cpu.yaml"

FORCE=0
if [[ "${1:-}" == "--force" ]]; then
    FORCE=1
fi

if command -v mamba &>/dev/null; then
    MAMBA_CMD="mamba"
elif command -v micromamba &>/dev/null; then
    MAMBA_CMD="micromamba"
elif [[ -n "${MAMBA_EXE:-}" && -x "${MAMBA_EXE}" ]]; then
    MAMBA_CMD="${MAMBA_EXE}"
else
    echo "Neither mamba nor micromamba found on PATH."
    echo "  Install Miniforge (bundles mamba):"
    echo "    curl -L https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -o miniforge.sh"
    echo "    bash miniforge.sh -b -p \"\${HOME}/miniforge3\""
    echo "    source \"\${HOME}/miniforge3/etc/profile.d/conda.sh\""
    echo "    source \"\${HOME}/miniforge3/etc/profile.d/mamba.sh\""
    echo
    echo "  Or expose the micromamba binary:"
    echo "    export PATH=\"/path/to/dir/containing/micromamba:\$PATH\""
    echo "    export MAMBA_EXE=/full/path/to/micromamba"
    exit 1
fi

echo "-> Using: ${MAMBA_CMD}"

if [[ ! -f "${YAML}" ]]; then
    echo "${YAML} not found."
    exit 1
fi

if "${MAMBA_CMD}" env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    if [[ "${FORCE}" -eq 1 ]]; then
        echo "-> Removing existing '${ENV_NAME}' env (--force) ..."
        "${MAMBA_CMD}" env remove -n "${ENV_NAME}" -y
    else
        echo "Env '${ENV_NAME}' already exists."
        echo "  To recreate: bash prereqs/0_env_setup/setup_env_cpu.sh --force"
        exit 1
    fi
fi

echo "-> Creating '${ENV_NAME}' from ${YAML} ..."
echo "   Environment creates can take 3 to 10 minutes."
echo "   Heartbeat every 20 s so the run does not look stuck."

"${MAMBA_CMD}" env create -y -n "${ENV_NAME}" -f "${YAML}" &
CREATE_PID=$!

START_TS=$(date +%s)
while kill -0 "${CREATE_PID}" 2>/dev/null; do
    sleep 20
    if kill -0 "${CREATE_PID}" 2>/dev/null; then
        ELAPSED=$(( $(date +%s) - START_TS ))
        printf "   ... still running (%dm %02ds elapsed) ...\n" $((ELAPSED / 60)) $((ELAPSED % 60))
    fi
done

CREATE_RC=0
wait "${CREATE_PID}" || CREATE_RC=$?
if [[ ${CREATE_RC} -ne 0 ]]; then
    echo "env create failed (exit ${CREATE_RC})."
    exit ${CREATE_RC}
fi

echo
echo "Done. To activate:"
echo "  ${MAMBA_CMD} activate ${ENV_NAME}"
echo
echo "Verify MFA:"
echo "  mfa version"
