#!/usr/bin/env bash
# Shared CI driver for RadianceErnie55 `radmath` + `radisa` CPU-only verification.
# Invoked by `.github/workflows/radmath-ci.yml` AND runnable locally without a GPU.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_RADIANCE_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

STAGE="all"
RADIANCE_DIR="${RADIANCE_DIR:-${DEFAULT_RADIANCE_DIR}}"
SUITE_DIR="${RADMATH_SUITE_DIR:-}"
PYTHON_BIN="${RADMATH_PYTHON:-}"
CLANGXX="${RADISA_CXX:-}"
LLVM_MC="${RADISA_LLVM_MC:-}"
HIP_FILES_CSV=""
BASE_REF=""
OUT_DIR="${RADMATH_CI_OUT:-/tmp/radmath-ci-out}"
BUILD_DIR="${RADMATH_CI_BUILD_DIR:-}"
SUMMARY_MD="${GITHUB_STEP_SUMMARY:-}"
STRICT_RADISA=0
SKIP_IF_UNCHANGED=0

usage() {
  cat <<'EOF'
Usage: scripts/ci/run_radmath_ci.sh [options]

Options:
  --stage <1|2|3|all>       Stage to run (default: all)
                              1 = radmath Z3/source proofs + R9700 config priors
                              2 = radisa GFX1201 CPU assembly ISA gate + LightGBM SoL table + chain_scalar_audit
                              3 = CPU-only CMake/Ninja schema, arch, core & emu CTest gate
  --radiance-dir <dir>      Path to RadianceErnie55 checkout (default: repo root)
  --suite-dir <dir>         Path to radiance-rdna4-isa-suite checkout
  --python <bin>            Python 3.12 interpreter with z3, lightgbm, numpy, pyyaml
  --clangxx <bin>           ROCm clang++ binary for --cuda-device-only -S --offload-arch=gfx1201
  --llvm-mc <bin>           ROCm llvm-mc binary for radisa check
  --hip-files <f1,f2,...>   Comma-separated .hip paths for Stage 2 (default: auto-detect git diff or r4d_hca_mf.hip)
  --base-ref <ref>          Git base ref for changed-file detection in Stage 2
  --out-dir <dir>           Output directory for .s files & JSON reports (default: /tmp/radmath-ci-out)
  --build-dir <dir>         CMake build directory for Stage 3 (default: <radiance-dir>/build-cpu-ci)
  --summary-md <file>       Markdown summary file (default: $GITHUB_STEP_SUMMARY or <out-dir>/summary.md)
  --strict                  Treat radisa warnings as errors in Stage 2
  --skip-if-unchanged       In Stage 2, exit 0 cleanly if no .hip/.h files changed vs --base-ref
  -h, --help                Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) STAGE="$2"; shift 2 ;;
    --radiance-dir) RADIANCE_DIR="$2"; shift 2 ;;
    --suite-dir) SUITE_DIR="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --clangxx) CLANGXX="$2"; shift 2 ;;
    --llvm-mc) LLVM_MC="$2"; shift 2 ;;
    --hip-files) HIP_FILES_CSV="$2"; shift 2 ;;
    --base-ref) BASE_REF="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --summary-md) SUMMARY_MD="$2"; shift 2 ;;
    --strict) STRICT_RADISA=1; shift ;;
    --skip-if-unchanged) SKIP_IF_UNCHANGED=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

RADIANCE_DIR="$(cd "${RADIANCE_DIR}" && pwd)"
mkdir -p "${OUT_DIR}"
if [[ -z "${SUMMARY_MD}" ]]; then
  SUMMARY_MD="${OUT_DIR}/radmath_ci_summary.md"
fi
if [[ -z "${BUILD_DIR}" ]]; then
  BUILD_DIR="${RADIANCE_DIR}/build-cpu-ci"
fi

# Auto-discover radiance-rdna4-isa-suite for Stages 1 & 2
resolve_suite_dir() {
  if [[ -n "${SUITE_DIR}" && -d "${SUITE_DIR}" ]]; then
    SUITE_DIR="$(cd "${SUITE_DIR}" && pwd)"
    return 0
  fi
  for cand in \
    "${RADIANCE_DIR}/../radiance-rdna4-isa-suite" \
    "${RADIANCE_DIR}/radiance-rdna4-isa-suite" \
    "/root/.gemini/antigravity-cli/scratch/radiance-rdna4-isa-suite"; do
    if [[ -d "${cand}/radmath" && -d "${cand}/radisa" ]]; then
      SUITE_DIR="$(cd "${cand}" && pwd)"
      return 0
    fi
  done
  echo "ERROR: radiance-rdna4-isa-suite not found. Pass --suite-dir or set RADMATH_SUITE_DIR." >&2
  exit 2
}

resolve_python() {
  if [[ -n "${PYTHON_BIN}" ]]; then
    return 0
  fi
  if [[ -n "${SUITE_DIR}" && -x "${SUITE_DIR}/.venv/bin/python" ]]; then
    PYTHON_BIN="${SUITE_DIR}/.venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
  else
    echo "ERROR: python3 not found." >&2
    exit 2
  fi
}

resolve_rocm_tools() {
  if [[ -z "${CLANGXX}" ]]; then
    for cand in \
      /opt/rocm/core-10.1/lib/llvm/bin/clang++ \
      /opt/rocm/llvm/bin/clang++ \
      /opt/rocm/lib/llvm/bin/clang++ \
      "$(command -v clang++ 2>/dev/null || true)"; do
      if [[ -n "${cand}" && -x "${cand}" ]]; then
        CLANGXX="${cand}"
        break
      fi
    done
  fi
  if [[ -z "${CLANGXX}" || ! -x "${CLANGXX}" ]]; then
    echo "ERROR: ROCm clang++ not found. Pass --clangxx or set RADISA_CXX." >&2
    exit 2
  fi
  if [[ -z "${LLVM_MC}" ]]; then
    local clang_dir
    clang_dir="$(dirname "${CLANGXX}")"
    if [[ -x "${clang_dir}/llvm-mc" ]]; then
      LLVM_MC="${clang_dir}/llvm-mc"
    elif [[ -x /opt/rocm/llvm/bin/llvm-mc ]]; then
      LLVM_MC="/opt/rocm/llvm/bin/llvm-mc"
    elif command -v llvm-mc >/dev/null 2>&1; then
      LLVM_MC="$(command -v llvm-mc)"
    fi
  fi
}

run_stage_1() {
  resolve_suite_dir
  resolve_python
  echo "=== Stage 1: radmath Z3/source proofs + R9700 negative silicon priors ==="
  echo "  RADIANCE_DIR=${RADIANCE_DIR}"
  echo "  SUITE_DIR=${SUITE_DIR}"
  echo "  PYTHON=${PYTHON_BIN}"

  local audit_json="${OUT_DIR}/radmath_libr4d_audit.json"
  PYTHONPATH="${SUITE_DIR}${PYTHONPATH:+:${PYTHONPATH}}" \
    "${PYTHON_BIN}" -m radmath audit-libr4d --radiance-dir "${RADIANCE_DIR}" > "${audit_json}"

  "${PYTHON_BIN}" - "${audit_json}" "${SUMMARY_MD}" <<'PY'
import json, sys
from pathlib import Path

rep = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
summary_path = Path(sys.argv[2])
passed = rep.get("passed", 0)
total = rep.get("total", 0)
status = rep.get("status", "FAIL")
elapsed = rep.get("elapsed_ms", 0.0)
print(f"[radmath-audit] status={status} passed={passed}/{total} elapsed_ms={elapsed}")
for c in rep.get("checks", []):
    print(f"  - {c.get('name')}: {c.get('status')}")

lines = [
    "### `radmath.libr4d_audit` Formal Z3 & Source Proofs",
    "",
    f"- **Result:** **{status}** (`{passed}/{total}` proofs passed in `{elapsed} ms`)",
    "",
    "| # | Check | Status |",
    "| :---: | :--- | :---: |",
]
for idx, c in enumerate(rep.get("checks", []), 1):
    lines.append(f"| {idx} | `{c.get('name')}` | **{c.get('status')}** |")
lines.append("")
summary_path.parent.mkdir(parents=True, exist_ok=True)
with summary_path.open("a", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")

if status != "PASS" or passed != total:
    sys.exit(1)
PY

  # Audit configs/*.yaml against R9700 negative silicon priors
  "${PYTHON_BIN}" "${SCRIPT_DIR}/radisa_pr_report.py" audit-configs \
    --radiance-dir "${RADIANCE_DIR}" \
    --suite-dir "${SUITE_DIR}" \
    --summary-md "${SUMMARY_MD}"

  # Verify tests/chain_scalar_audit.py syntax (full execution runs in Stage 2 with ROCm clang++)
  if [[ -f "${RADIANCE_DIR}/tests/chain_scalar_audit.py" ]]; then
    "${PYTHON_BIN}" -m py_compile "${RADIANCE_DIR}/tests/chain_scalar_audit.py"
    echo "[stage1] tests/chain_scalar_audit.py syntax OK"
    if [[ -n "${HIP_BUILD_DIR:-}" && -f "${HIP_BUILD_DIR}/compile_commands.json" ]]; then
      "${PYTHON_BIN}" "${RADIANCE_DIR}/tests/chain_scalar_audit.py" \
        "${HIP_BUILD_DIR}" "${OUT_DIR}/chain_scalar_stage1" --check
    fi
  fi
}

discover_stage2_hip_files() {
  local -a files=()
  if [[ -n "${HIP_FILES_CSV}" ]]; then
    IFS=',' read -r -a raw_arr <<< "${HIP_FILES_CSV}"
    for f in "${raw_arr[@]}"; do
      [[ -z "${f}" ]] && continue
      if [[ "${f}" = /* ]]; then
        files+=("${f}")
      else
        files+=("${RADIANCE_DIR}/${f}")
      fi
    done
    printf '%s\n' "${files[@]}"
    return 0
  fi

  local diff_ref="${BASE_REF}"
  # Guard against all-zero SHAs emitted on new-branch push events
  if [[ "${diff_ref}" =~ ^0+$ ]]; then
    diff_ref=""
  fi
  if [[ -z "${diff_ref}" ]]; then
    if git -c safe.directory='*' -C "${RADIANCE_DIR}" rev-parse --verify origin/main >/dev/null 2>&1; then
      diff_ref="origin/main"
    elif git -c safe.directory='*' -C "${RADIANCE_DIR}" rev-parse --verify HEAD~1 >/dev/null 2>&1; then
      diff_ref="HEAD~1"
    fi
  fi

  local has_header_change=0
  if [[ -n "${diff_ref}" ]]; then
    while IFS= read -r rel; do
      [[ -z "${rel}" ]] && continue
      if [[ "${rel}" =~ ^(libr4d|libgeneric)/.*\.hip$ && -f "${RADIANCE_DIR}/${rel}" ]]; then
        files+=("${RADIANCE_DIR}/${rel}")
      elif [[ "${rel}" =~ ^(libr4d|libr4d_ernie55|libgeneric|kernelcommon|abi)/.*\.(h|hpp|cuh)$ ]]; then
        has_header_change=1
      fi
    done < <(git -c safe.directory='*' -C "${RADIANCE_DIR}" diff --name-only "${diff_ref}...HEAD")
  fi

  if [[ ${#files[@]} -eq 0 ]]; then
    if [[ ${has_header_change} -eq 1 || ${SKIP_IF_UNCHANGED} -eq 0 ]]; then
      # Representative ERNIE-5.5 smoke unit (chained + unchained kernels, VOPD-heavy)
      if [[ -f "${RADIANCE_DIR}/libr4d/r4d_hca_mf.hip" ]]; then
        files+=("${RADIANCE_DIR}/libr4d/r4d_hca_mf.hip")
      fi
    fi
  fi

  if [[ ${#files[@]} -gt 0 ]]; then
    printf '%s\n' "${files[@]}"
  fi
}

run_stage_2() {
  resolve_suite_dir
  resolve_python
  resolve_rocm_tools
  echo "=== Stage 2: radisa GFX1201 CPU ISA gate + LightGBM SoL report ==="
  echo "  CLANGXX=${CLANGXX}"
  echo "  LLVM_MC=${LLVM_MC:-<auto>}"

  local -a hip_files=()
  while IFS= read -r f; do
    [[ -n "${f}" ]] && hip_files+=("${f}")
  done < <(discover_stage2_hip_files)

  if [[ ${#hip_files[@]} -eq 0 ]]; then
    echo "[stage2] No changed .hip/.h files to audit; skipping cleanly."
    return 0
  fi

  echo "[stage2] Auditing ${#hip_files[@]} HIP unit(s):"
  for f in "${hip_files[@]}"; do
    echo "  - ${f}"
  done

  local -a extra_args=()
  if [[ -n "${LLVM_MC}" ]]; then
    extra_args+=(--llvm-mc "${LLVM_MC}")
  fi
  if [[ ${STRICT_RADISA} -eq 1 ]]; then
    extra_args+=(--strict)
  fi
  local diff_ref="${BASE_REF}"
  if [[ "${diff_ref}" =~ ^0+$ ]]; then
    diff_ref=""
  fi
  if [[ -z "${diff_ref}" ]]; then
    if git -c safe.directory='*' -C "${RADIANCE_DIR}" rev-parse --verify origin/main >/dev/null 2>&1; then
      diff_ref="origin/main"
    elif git -c safe.directory='*' -C "${RADIANCE_DIR}" rev-parse --verify HEAD~1 >/dev/null 2>&1; then
      diff_ref="HEAD~1"
    fi
  fi
  if [[ -n "${diff_ref}" ]]; then
    extra_args+=(--base-ref "${diff_ref}")
  fi

  local cc_dir="${OUT_DIR}/stage2_cc"
  mkdir -p "${cc_dir}"

  "${PYTHON_BIN}" "${SCRIPT_DIR}/radisa_pr_report.py" isa-gate \
    --radiance-dir "${RADIANCE_DIR}" \
    --suite-dir "${SUITE_DIR}" \
    --clangxx "${CLANGXX}" \
    --out-dir "${OUT_DIR}/isa" \
    --summary-md "${SUMMARY_MD}" \
    --write-compile-commands "${cc_dir}/compile_commands.json" \
    "${extra_args[@]}" \
    "${hip_files[@]}"

  # Run upstream tests/chain_scalar_audit.py against the generated compile_commands.json
  if [[ -f "${RADIANCE_DIR}/tests/chain_scalar_audit.py" && -f "${cc_dir}/compile_commands.json" ]]; then
    echo "[stage2] Running tests/chain_scalar_audit.py --check ..."
    "${PYTHON_BIN}" "${RADIANCE_DIR}/tests/chain_scalar_audit.py" \
      "${cc_dir}" "${OUT_DIR}/chain_scalar_s" --check
  fi
}

run_stage_3() {
  echo "=== Stage 3: CPU-only CMake/Ninja schema, arch, core & emu tests ==="
  cmake -S "${RADIANCE_DIR}" -B "${BUILD_DIR}" -G Ninja \
    -DRAD_WITH_HIP=OFF \
    -DRAD_BUILD_FULL_R4D=OFF \
    -DCMAKE_BUILD_TYPE=RelWithDebInfo

  local -a desired_targets=(
    rad-schemas
    libref
    libavx
    glm
    spechub
    rad_suite_core
    rad_suite_server
    rad_suite_sched
    rad_suite_standalone
    ernie55_ffn_test
    ernie55_attn_test
    ernie55_dspark_test
    ernie55_test
    mem_test
  )

  local avail_targets
  avail_targets="$(ninja -C "${BUILD_DIR}" -t targets all | awk -F: '{print $1}')"
  local -a build_targets=()
  for t in "${desired_targets[@]}"; do
    if grep -qx "${t}" <<< "${avail_targets}"; then
      build_targets+=("${t}")
    else
      echo "[stage3] Note: optional target '${t}' not present in this build configuration."
    fi
  done

  if [[ ${#build_targets[@]} -eq 0 ]]; then
    echo "ERROR: No Stage 3 test targets found in ${BUILD_DIR}" >&2
    exit 1
  fi

  echo "[stage3] Building targets: ${build_targets[*]}"
  cmake --build "${BUILD_DIR}" --target "${build_targets[@]}" -j "$(nproc)"

  local ctest_regex="^(kernel_schema_sync|ops_doc|abi_layout_test|kernel_contract_test|r4d_ar2_coded_u4_test|ernie55_ffn_test|ernie55_attn_test|ernie55_dspark_test|ernie55_test|config_test|cvec_test|server_test|sched_test|mem_test)$"
  echo "[stage3] Running ctest -R '${ctest_regex}'"
  ctest --test-dir "${BUILD_DIR}" --output-on-failure --no-tests=error -R "${ctest_regex}"
}

case "${STAGE}" in
  1) run_stage_1 ;;
  2) run_stage_2 ;;
  3) run_stage_3 ;;
  all)
    run_stage_1
    run_stage_2
    run_stage_3
    ;;
  *)
    echo "ERROR: invalid --stage '${STAGE}' (expected 1, 2, 3, or all)" >&2
    exit 2
    ;;
esac
