#!/usr/bin/env bash
# Single-worker desktop prerequisite probe. This does not admit a generation job.
set -euo pipefail
root=$(realpath -e "${1:?Pass the feasibility directory}")
runtime=$(realpath -e "${2:?Pass the directory containing wan/ and packages/}")
conf=$(realpath -e "${3:?Pass the installed Infernix workerd TOML}")
venv=/data/nvme0/models/animation/.venvs/sam2
here=$(realpath -e "$(dirname "$0")")
libs=$(.venv/bin/python - "$conf" "$venv/bin/python" <<'PY'
import sys, tomllib
with open(sys.argv[1], 'rb') as file:
    adapters = tomllib.load(file)['adapters']
(sam,) = [a for a in adapters if a['command'] == sys.argv[2]]
print(sam['environment']['LD_LIBRARY_PATH'])
PY
)
code=$(cd "$runtime" && find wan -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum)
[[ $code == '49094fbb943955cfdb7fa12657d56e4443ed77afcdf601c13124d7df3ed16f80  -' ]]
(cd "$root" && sha256sum -c "$here/weights.sha256" && sha256sum -c - <<'SUMS'
9766536e68d87cf8509837c06877f1eb7733f99c7d35ab4cc302ab013adbd320  inputs/chart.mp4
79cdd99e0b5c1d1f1e85d92e6f97bf8cb2091663ae744914339477c60c994780  controls3/mask.mp4
SUMS
)
sha256sum "$here"/{wan.lock,wan_probe.py,wan-probe.sh}
# Hold the shared lock inside the admitted process until the sandbox exits.
amc admission exec --contract tool --timeout 30 --max-ram-usage 6GiB --runtime-max-sec 180 -- \
    flock -s -n -E 75 /run/infernix/gpu/atlas-7900xtx.lock bash -es -- \
    setpriv --no-new-privs bwrap --die-with-parent --unshare-user --unshare-all \
    --disable-userns --cap-drop ALL --new-session --clearenv --ro-bind /nix/store /nix/store \
    --ro-bind /sys /sys --dev /dev --dev-bind /dev/dri/renderD128 /dev/dri/renderD128 \
    --dev-bind /dev/kfd /dev/kfd --proc /proc --size 536870912 --tmpfs /tmp \
    --ro-bind "$venv" /sam --ro-bind "$runtime/packages" /overlay --ro-bind "$runtime/wan" /src/wan \
    --ro-bind "$root/wan" /weights --ro-bind "$root/inputs/chart.mp4" /chart.mp4 \
    --ro-bind "$root/controls3/mask.mp4" /mask.mp4 --ro-bind "$here/wan_probe.py" /probe.py \
    --ro-bind "$here/wan.lock" /wan.lock --remount-ro / --setenv LD_LIBRARY_PATH "$libs" \
    --setenv HOME /tmp --setenv PATH /sam/bin --setenv OMP_NUM_THREADS 4 --setenv OPENBLAS_NUM_THREADS 1 \
    --setenv TOKENIZERS_PARALLELISM false --setenv HF_HUB_OFFLINE 1 --setenv PYTHONPATH /overlay:/src \
    --setenv TORCH_FORCE_WEIGHTS_ONLY_LOAD 1 -- /sam/bin/python -P -s -B -u /probe.py \
    "$(readlink /proc/self/ns/net)" <<'ADMITTED'
canix host gpu-admission check --device atlas-7900xtx
group=/sys/fs/cgroup$(cut -d : -f3 /proc/self/cgroup)
test "$(cat "$group/memory.max")" -le 6442450944
echo "memory.max=$(cat "$group/memory.max") memory.swap.max=$(cat "$group/memory.swap.max")"
exec "$@" </dev/null
ADMITTED
