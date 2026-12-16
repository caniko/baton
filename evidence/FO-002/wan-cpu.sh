#!/usr/bin/env bash
# Offline, single-worker CPU diagnostic. No GPU device, publication or application job.
set -euo pipefail
umask 077
root=$(realpath -e "${1:?Pass the feasibility directory}")
runtime=$(realpath -e "${2:?Pass the staged Wan runtime}")
conf=$(realpath -e "${3:?Pass the installed Infernix workerd TOML}")
out=${4:?Pass a new private attempt directory}
here=$(realpath -e "$(dirname "$0")")
venv=/data/nvme0/models/animation/.venvs/sam2
BATON_HOME=$(realpath -e "${BATON_HOME:?Need the private home with pinned tools}")
export BATON_HOME
libs=$(.venv/bin/python - "$conf" "$venv/bin/python" <<'PY'
import sys, tomllib
with open(sys.argv[1], 'rb') as file:
    adapters = tomllib.load(file)['adapters']
(sam,) = [a for a in adapters if a['command'] == sys.argv[2]]
print(sam['environment']['LD_LIBRARY_PATH'])
from baton.codec import HASHES, TOOLS
from baton.store import checksum
for tool, digest in HASHES.items():
    assert checksum(TOOLS / tool) == digest, tool
PY
)
loader=$(realpath -e "${NIX_LD:?Need the Nix dynamic loader}")
ff=("$loader" "$BATON_HOME/tools/ffmpeg" -nostdin -v error -xerror -threads 2 -filter_threads 2)
mkdir "$out"
out=$(realpath -e "$out")
cd "$here"
date -u --iso-8601=seconds
git rev-parse HEAD
git diff --binary HEAD | sha256sum
sha256sum wan.lock wan_cpu.py wan-cpu.sh wan_probe.py weights.sha256
code=$(cd "$runtime" && find wan -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum)
[[ $code == '49094fbb943955cfdb7fa12657d56e4443ed77afcdf601c13124d7df3ed16f80  -' ]]
# Private copy: only the eager CUDA default argument in T5EncoderModel.__init__ changes.
[[ $(sha256sum < "$runtime/cpu-t5.py") == '263e34a09f0b3e815c6acb19c7ed4845d49eb24bac9fff22ee155239d194ffc8  -' ]]
(cd "$root" && sha256sum -c "$here/weights.sha256" && sha256sum -c - <<'SUMS'
9766536e68d87cf8509837c06877f1eb7733f99c7d35ab4cc302ab013adbd320  inputs/chart.mp4
79cdd99e0b5c1d1f1e85d92e6f97bf8cb2091663ae744914339477c60c994780  controls3/mask.mp4
SUMS
)
cd "$out"
for source in "$root/inputs/chart.mp4" "$root/controls3/mask.mp4"; do
    name=${source##*/}
    "${ff[@]}" -i "$source" -frames:v 9 -pix_fmt rgb24 -threads 2 -f rawvideo "$name.rgb"
    "${ff[@]}" -f rawvideo -pix_fmt rgb24 -s 832x480 -r 16 -i "$name.rgb" -threads 2 -c:v libx264rgb -crf 0 "$name"
    "${ff[@]}" -i "$name" -pix_fmt rgb24 -threads 2 -f rawvideo - | cmp "$name.rgb" -
    sha256sum "$name" "$name.rgb"
done
: > generated.rgb
amc admission exec --contract tool --timeout 300 --max-ram-usage 14GiB --runtime-max-sec 3000 -- \
    bash -es -- nice -n 10 setpriv --no-new-privs bwrap --die-with-parent --unshare-user \
    --unshare-all --disable-userns --cap-drop ALL --new-session --clearenv \
    --ro-bind /nix/store /nix/store --ro-bind /sys /sys --dev /dev --proc /proc \
    --size 536870912 --tmpfs /tmp --ro-bind "$venv" /sam --ro-bind "$runtime/packages" /overlay \
    --ro-bind "$runtime/wan" /src/wan --ro-bind "$runtime/cpu-t5.py" /src/wan/modules/t5.py \
    --ro-bind "$root/wan" /weights --ro-bind "$out/chart.mp4" /chart.mp4 --ro-bind "$out/mask.mp4" /mask.mp4 \
    --ro-bind "$here/wan_cpu.py" /diagnostic.py --ro-bind "$here/wan_probe.py" /src/wan_probe.py \
    --ro-bind "$here/wan.lock" /wan.lock --bind "$out/generated.rgb" /generated.rgb --remount-ro / \
    --setenv LD_LIBRARY_PATH "$libs" --setenv HOME /tmp --setenv PATH /sam/bin --setenv PYTHONPATH /overlay:/src \
    --setenv OMP_NUM_THREADS 6 --setenv MKL_NUM_THREADS 6 --setenv OPENBLAS_NUM_THREADS 1 \
    --setenv TOKENIZERS_PARALLELISM false --setenv HF_HUB_OFFLINE 1 --setenv TORCH_FORCE_WEIGHTS_ONLY_LOAD 1 \
    -- /sam/bin/python -P -s -B -u /diagnostic.py "$(readlink /proc/self/ns/net)" <<'ADMITTED'
group=/sys/fs/cgroup$(cut -d : -f3 /proc/self/cgroup)
test "$(cat "$group/memory.max")" -le 15032385536
ulimit -f 65536
echo "memory.max=$(cat "$group/memory.max") memory.swap.max=$(cat "$group/memory.swap.max")"
trap 'echo "memory.peak=$(cat "$group/memory.peak") swap.peak=$(cat "$group/memory.swap.peak")"' EXIT
"$@" </dev/null
ADMITTED
[[ $(stat -c %s generated.rgb) == 10782720 ]]
if cmp -s chart.mp4.rgb generated.rgb; then echo 'Input copy rejected' >&2; exit 1; fi
"${ff[@]}" -f rawvideo -pix_fmt rgb24 -s 832x480 -r 16 -i generated.rgb -threads 2 -c:v libx264rgb -crf 0 generated.mp4
"${ff[@]}" -i generated.mp4 -pix_fmt rgb24 -threads 2 -f rawvideo - | cmp generated.rgb -
"$loader" "$BATON_HOME/tools/ffprobe" -v error -count_frames -select_streams v:0 \
    -show_entries stream=width,height,avg_frame_rate,nb_read_frames -of json generated.mp4 | tee probe.json | \
    jq -e '.streams == [{width:832,height:480,avg_frame_rate:"16/1",nb_read_frames:"9"}]'
sha256sum generated.rgb generated.mp4 probe.json
date -u --iso-8601=seconds
