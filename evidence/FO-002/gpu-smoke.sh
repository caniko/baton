#!/usr/bin/env bash
# NixOS/RADV device and isolation check. Not an inference worker or a way to run arbitrary jobs.
set -euo pipefail

check_gpu() {
    export PATH=$1
    [[ $(readlink /proc/self/ns/net) != "$2" && ! -e /home && ! -e /run ]]
    devices=(/dev/dri/*)
    [[ ${devices[*]} == /dev/dri/renderD128 ]]
    while read -r name _; do
        if [[ $name == *: && $name != lo: ]]; then exit 1; fi
    done < /proc/net/dev
    echo "network namespace distinct, no external interface, only ${devices[*]}"
    base=("$3" /ffmpeg -nostdin -hide_banner -xerror -filter_threads 2 -threads 2)
    out=(-threads 2 -f framehash -hash sha256)
    # Pure transpose reads (y, x); the pinned hflip_vulkan shader is off by one.
    "${base[@]}" -v error -i /chart.mp4 -vf format=rgba,transpose=cclock_flip "${out[@]}" /tmp/cpu
    "${base[@]}" -v verbose -init_hw_device vulkan=vk:0 -filter_hw_device vk \
        -i /chart.mp4 -vf format=rgba,hwupload,transpose_vulkan=cclock_flip,hwdownload,format=rgba \
        "${out[@]}" /tmp/gpu 2>/tmp/device || { cat /tmp/device >&2; exit 1; }
    grep -F "Device 0 selected:" /tmp/device | grep -F "(discrete)"
    grep -F "Shader transpose size:" /tmp/device
    [[ $(grep -c "^0," /tmp/gpu) == 81 ]]
    cmp /tmp/cpu /tmp/gpu
    sha256sum /tmp/cpu /tmp/gpu
}

: "${BATON_HOME:?Set the private data home containing the pinned FFmpeg}"
input=$(realpath -e "${1:?Pass the generated input directory}/chart.mp4")
ffmpeg=$BATON_HOME/tools/ffmpeg
expected=$(.venv/bin/python -c 'from baton.codec import HASHES; print(HASHES["ffmpeg"])')
[[ $(sha256sum < "$ffmpeg") == "$expected  -" ]]
sha256sum < "$input"
loader=$(realpath -e "${NIX_LD:?Need the Nix dynamic loader}")
icd=$(realpath -e /run/opengl-driver/share/vulkan/icd.d/radeon_icd.x86_64.json)
lib=$(dirname "$(realpath -e /run/opengl-driver/lib/libvulkan.so)")
gcc_lib=$(dirname "$(gcc -print-file-name=libgcc_s.so.1)")
canix host gpu-admission check --device "${2:?Pass the managed GPU admission label}"
systemd-run --user --pipe --wait --collect --expand-environment=no -p MemoryMax=1G -p MemorySwapMax=0 \
    -p TasksMax=64 -p CPUQuota=200% -p RuntimeMaxSec=20s -p NoNewPrivileges=yes -- \
    bwrap --die-with-parent --unshare-user --unshare-all --disable-userns --cap-drop ALL \
    --new-session --clearenv --ro-bind /nix/store /nix/store --ro-bind /sys /sys \
    --dev /dev --dev-bind /dev/dri/renderD128 /dev/dri/renderD128 --proc /proc \
    --size 67108864 --tmpfs /tmp --ro-bind "$ffmpeg" /ffmpeg --ro-bind "$input" /chart.mp4 \
    --remount-ro / --setenv XDG_RUNTIME_DIR /tmp --setenv VK_DRIVER_FILES "$icd" \
    --setenv LD_LIBRARY_PATH "$lib:$gcc_lib" --setenv MESA_SHADER_CACHE_DISABLE true \
    -- "$(realpath "$(type -P bash)")" -euc "$(declare -f check_gpu); check_gpu \"\$@\"" smoke \
    "$(dirname "$(type -P readlink)"):$(dirname "$(type -P grep)"):$(dirname "$(type -P cmp)")" \
    "$(readlink /proc/self/ns/net)" "$loader" </dev/null
