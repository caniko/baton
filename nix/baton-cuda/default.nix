{
  lib,
  runCommand,
  rustc,
  stdenv,
  bubblewrap,
  python3,
  coreutils,
  ffmpeg-headless,
}:
runCommand "baton-cuda-python" {
  nativeBuildInputs = [rustc stdenv.cc];
  BATON_MEMORY_MAX = toString (16 * 1024 * 1024 * 1024);
  BATON_GPU_LOCK = "/run/lock/baton-gpu.lock";
  BATON_GPU_CHECK = "/run/current-system/sw/bin/gpu-admission-check";
  BATON_BWRAP = lib.getExe' bubblewrap "bwrap";
  BATON_PYTHON = "${python3}/bin/python3";
  BATON_PATH = lib.makeBinPath [python3 coreutils ffmpeg-headless stdenv.cc];
  BATON_CC = "${stdenv.cc}/bin/cc";
  meta.mainProgram = "baton-cuda-python";
} ''
  mkdir -p "$out/bin"
  rustc --crate-name baton_cuda --edition=2021 -O ${./main.rs} -o "$out/bin/baton-cuda-python"
''
