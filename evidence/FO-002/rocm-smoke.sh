#!/usr/bin/env bash
# Desktop qualification only. No worker credentials, network or write access to shared models.
set -euo pipefail
umask 077
: "${BATON_HOME:?Need the private data home with pinned FFmpeg}"
root=$(realpath -e "${1:?Pass the directory containing inputs/, sam/ and depth/}")
out=${2:?Pass a new output directory}
conf=$(realpath -e "${3:?Pass the installed Infernix workerd TOML}")
venv=/data/nvme0/models/animation/.venvs/sam2
libs=$(.venv/bin/python - "$conf" "$venv/bin/python" <<'PY'
import sys, tomllib
with open(sys.argv[1], 'rb') as file:
    adapters = tomllib.load(file)['adapters']
(sam,) = [a for a in adapters if a['command'] == sys.argv[2]]
print(sam['environment']['LD_LIBRARY_PATH'])
PY
)
expected=$(.venv/bin/python -c 'from baton.codec import HASHES; print(HASHES["ffmpeg"])')
ffmpeg=$BATON_HOME/tools/ffmpeg
[[ $(sha256sum < "$ffmpeg") == "$expected  -" ]]
[[ $(sha256sum < "$root/inputs/checksums.sha256") == 'e732bbe0560fe54e918926b21e65954c8fe5bebb8c37abcea0c9886f00716dec  -' ]]
(cd "$root/inputs" && sha256sum -c checksums.sha256)
grep -E '  (sam|depth)/' evidence/FO-002/weights.sha256 | (cd "$root" && sha256sum -c -)
code=$(cd "$root/depth" && find depth_anything_v2 -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum)
[[ $code == '9fe9ac1bb2d8ac13adf95e77e7690f0c6280bd4bca36f3ec24a8c286c658ed65  -' ]]
site=$PWD/.venv/lib/python3.13/site-packages
mkdir "$out"
out=$(realpath -e "$out")
mkdir "$out/frames" "$out/hidden"
ff=("$(realpath -e "${NIX_LD:?Need the Nix dynamic loader}")" "$ffmpeg" -nostdin -v error -xerror)
jpeg=(-threads 2 -q:v 2 -pix_fmt yuvj444p -start_number 0)
"${ff[@]}" -threads 2 -i "$root/inputs/source.mp4" "${jpeg[@]}" "$out/frames/%05d.jpg" \
    -vf "drawbox=x=0:y=0:w=400:h=480:color=black:t=fill:enable='between(n,8,15)'" \
    -frames:v 24 "${jpeg[@]}" "$out/hidden/%05d.jpg"
(cd "$out" && sha256sum frames/*.jpg hidden/*.jpg) > "$out/frames.sha256"
sha256sum < "$out/frames.sha256"
mounts=()
for file in masks.gray mask.gray depth.gray; do
    : > "$out/$file"
    mounts+=(--bind "$out/$file" "/$file")
done
# Participate as a bounded desktop tenant; never unload the serving model or overlap an exclusive job.
exec 9</run/infernix/gpu/atlas-7900xtx.lock
flock -s -n 9 || exit 75
canix host gpu-admission check --device atlas-7900xtx
systemd-run --user --pipe --wait --collect --expand-environment=no -p MemoryMax=6G -p MemorySwapMax=0 \
    -p CPUQuota=400% -p TasksMax=128 -p RuntimeMaxSec=90s -p LimitFSIZE=64M -p NoNewPrivileges=yes -- \
    bwrap --die-with-parent --unshare-user --unshare-all --disable-userns --cap-drop ALL \
    --new-session --clearenv --ro-bind /nix/store /nix/store --ro-bind /sys /sys \
    --dev /dev --dev-bind /dev/dri/renderD128 /dev/dri/renderD128 --dev-bind /dev/kfd /dev/kfd \
    --proc /proc --size 536870912 --tmpfs /tmp --ro-bind "$venv" /sam \
    --ro-bind "$root/sam/sam2.1_hiera_small.pt" /model.pt --ro-bind "$out/frames" /frames \
    --ro-bind "$root/inputs" /inputs --ro-bind "$out/hidden" /hidden "${mounts[@]}" \
    --ro-bind "$root/depth/depth_anything_v2_vits.pth" /depth.pth \
    --ro-bind "$root/depth/depth_anything_v2" /external/depth_anything_v2 \
    --ro-bind "$site/cv2" /external/cv2 --ro-bind "$site/opencv_python_headless.libs" /external/opencv_python_headless.libs \
    --ro-bind "$PWD/evidence/FO-002/rocm_smoke.py" /probe.py --remount-ro / \
    --setenv LD_LIBRARY_PATH "$libs" --setenv HOME /tmp --setenv PATH /sam/bin --setenv OMP_NUM_THREADS 2 \
    --setenv PYTHONPATH /external --setenv TORCH_FORCE_WEIGHTS_ONLY_LOAD 1 -- /sam/bin/python -P -s -B -u /probe.py \
    "$(readlink /proc/self/ns/net)" </dev/null
exec 9<&-
[[ $(stat -c %s "$out/masks.gray") == 47923200 ]]
for control in mask depth; do
    [[ $(stat -c %s "$out/$control.gray") == 32348160 ]]
    "${ff[@]}" -f rawvideo -pix_fmt gray -s 832x480 -r 16 -i "$out/$control.gray" \
        -threads 2 -c:v libx264rgb -crf 0 "$out/$control.mp4"
    "${ff[@]}" -threads 2 -i "$out/$control.mp4" -pix_fmt gray -threads 2 -f rawvideo - | cmp "$out/$control.gray" -
done
(cd "$out" && sha256sum masks.gray mask.gray mask.mp4 depth.gray depth.mp4)
