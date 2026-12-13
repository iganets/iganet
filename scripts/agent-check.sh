#!/usr/bin/env bash
set -euo pipefail

usage() {
  printf 'Usage: %s <configured-build-dir> <explicit-target> [--build-only]\n' "$0" >&2
  exit 2
}

[[ $# -eq 2 || $# -eq 3 ]] || usage
build_dir=$1
target=$2
mode=${3:-}
[[ -z "$mode" || "$mode" == --build-only ]] || usage

# The default mode allows only the project's unit-test naming pattern.
# Build-only may select a concrete target, but never an aggregate or admin action.
case "$target" in
  all|ALL_BUILD|clean|install|test|RUN_TESTS|package|package_source|rebuild_cache|edit_cache|docs|Doxygen|iganet_tutorials|iganet_pch)
    printf 'Refusing aggregate or administrative target: %s\n' "$target" >&2
    exit 2
    ;;
esac
[[ "$target" =~ ^[A-Za-z0-9_]+$ ]] || usage
if [[ -z "$mode" && "$target" != unittest_* ]]; then
  printf 'Test mode requires an explicit unittest_* target; use --build-only for examples.\n' >&2
  exit 2
fi
[[ -f "$build_dir/CMakeCache.txt" ]] || {
  printf 'Not a configured CMake build directory: %s\n' "$build_dir" >&2
  exit 2
}

config=${IGANET_AGENT_CONFIG:-}
set -x
if [[ -n "$config" ]]; then
  cmake --build "$build_dir" --config "$config" --target "$target" --parallel 2
  if [[ "$mode" != --build-only ]]; then
    ctest --test-dir "$build_dir" -C "$config" --output-on-failure --no-tests=error -R "^${target}\$"
  fi
else
  cmake --build "$build_dir" --target "$target" --parallel 2
  if [[ "$mode" != --build-only ]]; then
    ctest --test-dir "$build_dir" --output-on-failure --no-tests=error -R "^${target}\$"
  fi
fi
