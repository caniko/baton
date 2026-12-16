#!/usr/bin/env bash
# Run only through Canix compute on attached Nomad. No serving changes or network in Python.
set -euo pipefail
umask 077
hostname
[[ $(hostname -s) == nomad && $(id -un) == can && $PWD == /data/can/adjacent/baton ]]
base=$(realpath -e "${1:?Pass a private directory on the root filesystem}")
mode=${2:?Pass diagnostic, preview, or suite}
[[ $base =~ ^/var/tmp/baton-wan\.[[:alnum:]]+$ && $(stat -c %u:%a "$base") == "$UID:700" ]]
shift 2
extra_args=("$@")
case $mode in
    diagnostic) frames=9; deadline=600 ;;
    preview) frames=81; deadline=2700 ;;
    suite)
        [[ ${#extra_args[@]} -ge 2 ]] || exit 64
        deadline=3300
        ;;
    *) exit 64 ;;
esac
here=$(realpath -e "$(dirname "$0")")
group=/sys/fs/cgroup$(cut -d : -f3 /proc/self/cgroup)
date -u --iso-8601=seconds
printf 'cgroup %s\n' "$group"
echo "memory.max=$(cat "$group/../memory.max") memory.swap.max=$(cat "$group/../memory.swap.max")"
sha256sum "$here"/{wan_cpu.py,wan_probe.py,wan_cuda.py,wan-cuda.sh}
# Wait for a natural release, then let the installed worker acquire and measure for itself.
flock -x -w 180 -E 75 9 9</run/infernix/gpu/nomad-4090l.lock
mkdir -p target
job=$(mktemp -d "$PWD/target/wan.XXXXXXXX")
sender=''
cleanup() {
    if [[ -n $sender ]]; then
        kill "$sender" 2>/dev/null || :
        wait "$sender" || :
    fi
    rm -f "$job/inputs" "$job"/*.rgb
    rmdir "$job"
    echo "memory.peak=$(cat "$group/memory.peak") swap.peak=$(cat "$group/memory.swap.peak")"
}
trap cleanup EXIT
# Only a FIFO crosses into the worker's private tmpfs. Never copy weights to /data.
mkfifo "$job/inputs"
(cd "$base" && exec tar -cf "$job/inputs" nomad-input nomad-overlay nomad-overlay.sha256 wan) &
sender=$!
timeout -k 15s "$deadline" baton-cuda-python -u "$here/wan_cuda.py" "$job" "$mode" "${extra_args[@]}"
wait "$sender"
sender=''
out=$(mktemp -d "$base/$mode.XXXXXXXX")
if [[ $mode == suite ]]; then
    shopt -s nullglob
    outputs=("$job"/*.rgb)
    [[ ${#outputs[@]} -ge 1 ]]
    for rgb_file in "${outputs[@]}"; do
        mv "$rgb_file" "$out/"
    done
    sha256sum "$out"/*.rgb
else
    [[ $(stat -c %s "$job/generated.rgb") == $((frames * 832 * 480 * 3)) ]]
    mv "$job/generated.rgb" "$out/"
    sha256sum "$out/generated.rgb"
fi
date -u --iso-8601=seconds
