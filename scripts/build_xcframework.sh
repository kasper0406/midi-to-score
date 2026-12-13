#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FFI_INCLUDE_DIR="${ROOT_DIR}/crates/score-ffi/include"
SWIFT_PKG_DIR="${ROOT_DIR}/ios/MidiToScore"
SWIFT_C_DIR="${SWIFT_PKG_DIR}/Sources/CMidiToScore"
OUT_XCFW="${SWIFT_PKG_DIR}/ScoreFFI.xcframework"
TARGET_DIR="${CARGO_TARGET_DIR:-${ROOT_DIR}/target}"

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "error: scripts/build_xcframework.sh must run on macOS (Xcode / lipo / xcodebuild required)." >&2
    exit 1
fi

for cmd in cargo rustup rustc lipo xcodebuild cmp; do
    if ! command -v "${cmd}" >/dev/null 2>&1; then
        echo "error: required tool '${cmd}' not found in PATH." >&2
        exit 1
    fi
done

cmp -s "${FFI_INCLUDE_DIR}/midi_to_score.h" "${SWIFT_C_DIR}/midi_to_score.h" || {
    echo "error: ${SWIFT_C_DIR}/midi_to_score.h differs from ${FFI_INCLUDE_DIR}/midi_to_score.h" >&2
    exit 1
}
cmp -s "${FFI_INCLUDE_DIR}/module.modulemap" "${SWIFT_C_DIR}/module.modulemap" || {
    echo "error: ${SWIFT_C_DIR}/module.modulemap differs from ${FFI_INCLUDE_DIR}/module.modulemap" >&2
    exit 1
}

OFFLINE_FLAG=()
if [[ "${MTS_CARGO_OFFLINE:-0}" == "1" ]]; then
    OFFLINE_FLAG+=(--offline)
fi

TREE_OUT="$(cargo tree -p score-ffi ${OFFLINE_FLAG[@]+"${OFFLINE_FLAG[@]}"} --manifest-path "${ROOT_DIR}/Cargo.toml")"
if echo "${TREE_OUT}" | grep -Eq '\b(pyo3|numpy|score-baseline)\b'; then
    echo "error: score-ffi dependency tree contains forbidden crate (pyo3/numpy/score-baseline)." >&2
    exit 1
fi

IOS_TARGETS=(
    "aarch64-apple-ios"
    "aarch64-apple-ios-sim"
    "x86_64-apple-ios"
)

INSTALLED_TARGETS="$(rustup target list --installed)"
for t in "${IOS_TARGETS[@]}"; do
    if ! echo "${INSTALLED_TARGETS}" | grep -qx "${t}"; then
        echo "error: Rust target '${t}' is not installed. Install with: rustup target add ${t}" >&2
        exit 1
    fi
done

export CARGO_PROFILE_RELEASE_LTO="${CARGO_PROFILE_RELEASE_LTO:-thin}"
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS="${CARGO_PROFILE_RELEASE_CODEGEN_UNITS:-1}"

for t in "${IOS_TARGETS[@]}"; do
    echo "Building score-ffi (release + LTO, iOS 18) for ${t}..."
    IPHONEOS_DEPLOYMENT_TARGET="18.0" cargo build --release -p score-ffi --target "${t}" \
        ${OFFLINE_FLAG[@]+"${OFFLINE_FLAG[@]}"} --manifest-path "${ROOT_DIR}/Cargo.toml"
done

WORK_TMP="$(mktemp -d)"
cleanup() {
    rm -rf "${WORK_TMP}"
}
trap cleanup EXIT

SIM_FAT_LIB="${WORK_TMP}/libscore_ffi_sim.a"
lipo -create \
    "${TARGET_DIR}/aarch64-apple-ios-sim/release/libscore_ffi.a" \
    "${TARGET_DIR}/x86_64-apple-ios/release/libscore_ffi.a" \
    -output "${SIM_FAT_LIB}"

MACOS_LIB="${WORK_TMP}/libscore_ffi_macos.a"
if echo "${INSTALLED_TARGETS}" | grep -qx "aarch64-apple-darwin" && echo "${INSTALLED_TARGETS}" | grep -qx "x86_64-apple-darwin"; then
    for t in "aarch64-apple-darwin" "x86_64-apple-darwin"; do
        echo "Building score-ffi (release + LTO, macOS 15) for ${t}..."
        MACOSX_DEPLOYMENT_TARGET="15.0" cargo build --release -p score-ffi --target "${t}" \
            ${OFFLINE_FLAG[@]+"${OFFLINE_FLAG[@]}"} --manifest-path "${ROOT_DIR}/Cargo.toml"
    done
    lipo -create \
        "${TARGET_DIR}/aarch64-apple-darwin/release/libscore_ffi.a" \
        "${TARGET_DIR}/x86_64-apple-darwin/release/libscore_ffi.a" \
        -output "${MACOS_LIB}"
else
    MACOS_HOST_TARGET="$(rustc -vV | awk '/^host:/{print $2}')"
    echo "Building score-ffi (release + LTO, macOS 15) for host ${MACOS_HOST_TARGET}..."
    MACOSX_DEPLOYMENT_TARGET="15.0" cargo build --release -p score-ffi --target "${MACOS_HOST_TARGET}" \
        ${OFFLINE_FLAG[@]+"${OFFLINE_FLAG[@]}"} --manifest-path "${ROOT_DIR}/Cargo.toml"
    cp "${TARGET_DIR}/${MACOS_HOST_TARGET}/release/libscore_ffi.a" "${MACOS_LIB}"
fi

rm -rf "${OUT_XCFW}"
xcodebuild -create-xcframework \
    -library "${TARGET_DIR}/aarch64-apple-ios/release/libscore_ffi.a" \
    -library "${SIM_FAT_LIB}" \
    -library "${MACOS_LIB}" \
    -output "${OUT_XCFW}"

echo "Successfully built ${OUT_XCFW}"
