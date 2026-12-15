#!/usr/bin/env bash
# Runs inside a bounded transient user unit. Hold both locks until the predictor exits.
set -euo pipefail
exec 8>"${XDG_RUNTIME_DIR:?}/baton-sam.lock"
flock -n 8 || exit 75
exec 9</run/infernix/gpu/atlas-7900xtx.lock
flock -s -n 9 || exit 75
canix host gpu-admission check --device atlas-7900xtx >&2 || exit 75
bwrap --die-with-parent --unshare-user --unshare-all --disable-userns --cap-drop ALL \
    --new-session --clearenv --ro-bind /nix/store /nix/store --ro-bind /sys /sys \
    --dev /dev --dev-bind /dev/dri/renderD128 /dev/dri/renderD128 --dev-bind /dev/kfd /dev/kfd \
    --proc /proc --size 536870912 --tmpfs /tmp --ro-bind "$1" /sam \
    --ro-bind "$2" /model.pt --ro-bind "$3/input" /input --bind "$3/output" /output \
    --ro-bind "$4" /predict.py --remount-ro / --setenv LD_LIBRARY_PATH "$5" \
    --setenv HOME /tmp --setenv PATH /sam/bin --setenv OMP_NUM_THREADS 2 \
    --setenv TORCH_FORCE_WEIGHTS_ONLY_LOAD 1 -- /sam/bin/python -P -s -B -u /predict.py
