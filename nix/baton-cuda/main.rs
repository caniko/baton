//! Nomad's offline Python entry point, inside a Canix adjacent-run service.
use std::env;
use std::fs::{self, File, TryLockError};
use std::io::{self, Error};
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Command, ExitCode};

const MIRROR: &str = "/data/can/adjacent/baton";
const DENIED: u8 = 75;

fn baton_slice(cgroup: &str) -> Option<&str> {
    let (slice, service) = cgroup.trim().strip_prefix("0::")?.rsplit_once('/')?;
    let id = service
        .strip_prefix("canix-adjacent-baton-")?
        .strip_suffix(".service")?;
    (slice.ends_with("/canix-adjacent-baton.slice")
        && !id.is_empty()
        && id.bytes().all(|b| b.is_ascii_digit()))
    .then_some(slice)
}

fn require_placement() -> io::Result<()> {
    let cgroup = fs::read_to_string("/proc/self/cgroup")?;
    let slice = baton_slice(&cgroup).ok_or_else(|| Error::other("not in a Baton adjacent run"))?;
    let limits = Path::new("/sys/fs/cgroup").join(slice.trim_start_matches('/'));
    if fs::read_to_string("/etc/canix-profiles/atlas-adjacent.enable")?.trim() != "true"
        || !env::current_dir()?.starts_with(MIRROR)
        || fs::read_to_string(limits.join("memory.max"))?.trim() != env!("BATON_MEMORY_MAX")
        || fs::read_to_string(limits.join("memory.swap.max"))?.trim() != "0"
    {
        return Err(Error::other(
            "Baton requires attached Nomad and its bounded project slice",
        ));
    }
    // The remote launcher, not systemd-run's child, owns both exclusive leases.
    for path in [
        "/data/can/adjacent/.compute.lock",
        "/data/can/adjacent/.baton.active.lock",
    ] {
        match File::open(path)?.try_lock_shared() {
            Err(TryLockError::WouldBlock) => (),
            Err(TryLockError::Error(e)) => return Err(e),
            Ok(()) => return Err(Error::other(format!("missing adjacent-run lease: {path}"))),
        }
    }
    Ok(())
}

fn measured_admission(success: bool, output: &[u8]) -> bool {
    // Infernix also returns success for operator overrides. Only accept a measurement.
    success && output.starts_with(b"admit: foreign GPU use within limits:")
}

fn main() -> io::Result<ExitCode> {
    require_placement()?;
    let lock = File::open(env!("BATON_GPU_LOCK"))?;
    match lock.try_lock() {
        Ok(()) => (),
        Err(TryLockError::WouldBlock) => {
            eprintln!("Baton: GPU is in use");
            return Ok(ExitCode::from(DENIED));
        }
        Err(TryLockError::Error(e)) => return Err(e),
    }
    let mut argv = env!("BATON_GPU_CHECK").lines();
    let check = Command::new(
        argv.next()
            .ok_or_else(|| Error::other("missing GPU probe"))?,
    )
    .env_clear()
    .args(argv)
    .output()?;
    if !measured_admission(check.status.success(), &check.stdout) {
        eprintln!(
            "Baton: measured GPU admission required; probe returned {}: {}{}",
            check.status,
            String::from_utf8_lossy(&check.stdout),
            String::from_utf8_lossy(&check.stderr)
        );
        return Ok(ExitCode::from(DENIED));
    }

    let mut worker = sandbox(lock);
    worker.args([
        "--bind",
        MIRROR,
        MIRROR,
        "--ro-bind-try",
        "/data/models/baton",
        "/data/models/baton",
    ]);
    for path in ["/run/opengl-driver", "/sys", "/bin/sh"] {
        worker.args(["--ro-bind", path, path]);
    }
    for path in ["/dev/nvidiactl", "/dev/nvidia0", "/dev/nvidia-uvm"] {
        worker.args(["--dev-bind", path, path]);
    }
    Err(worker
        .arg("--chdir")
        .arg(env::current_dir()?)
        .args(["--", env!("BATON_PYTHON"), "-sB"])
        .args(env::args_os().skip(1))
        .exec())
}

fn sandbox(lock: File) -> Command {
    // adjacent-run supplies /dev/null as stdin. Give fd 0 to bubblewrap's PID
    // namespace supervisor instead: it holds the lease even if Python closes
    // its descriptors. The kernel tears down the namespace on supervisor death.
    let mut worker = Command::new(env!("BATON_BWRAP"));
    worker.stdin(lock).env_clear().args([
        "--sync-fd",
        "0",
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--dir",
        "/tmp/home",
        "--ro-bind",
        "/nix/store",
        "/nix/store",
    ]);
    worker
        .env("HOME", "/tmp/home")
        .env("PATH", env!("BATON_PATH"))
        .env("CC", env!("BATON_CC"))
        .env("LD_LIBRARY_PATH", "/run/opengl-driver/lib")
        .env("CUDA_VISIBLE_DEVICES", "0")
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env("HF_HUB_DISABLE_TELEMETRY", "1")
        .env("OMP_NUM_THREADS", "1")
        .env("MKL_NUM_THREADS", "1")
        .env("OPENBLAS_NUM_THREADS", "1");
    worker
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_baton_transient_service_in_its_own_slice_qualifies() {
        let parent =
            "/user.slice/user-1000.slice/user@1000.service/canix.slice/canix-adjacent.slice";
        let slice = format!("{parent}/canix-adjacent-baton.slice");
        let service = "canix-adjacent-baton-1797370800000000000.service";
        assert_eq!(
            baton_slice(&format!("0::{slice}/{service}\n")),
            Some(slice.as_str())
        );
        assert_eq!(
            baton_slice(&format!(
                "0::{parent}/canix-adjacent-phemus.slice/{service}"
            )),
            None
        );
        assert_eq!(
            baton_slice(&format!("0::{slice}/canix-adjacent-baton-other-1.service")),
            None
        );
    }

    #[test]
    fn overrides_and_failed_measurements_do_not_admit() {
        let measured =
            b"admit: foreign GPU use within limits: 0.0 GiB VRAM, 0% busy; limits 2 GiB / 15%\n";
        assert!(measured_admission(true, measured));
        assert!(!measured_admission(false, measured));
        assert!(!measured_admission(
            true,
            b"admit: operator override until further notice\n"
        ));
        assert!(!measured_admission(
            false,
            b"deny: no fresh GPU admission verdict\n"
        ));
    }

    #[test]
    fn offline_supervisor_holds_the_lock_through_stdio_close_and_releases_on_crash()
    -> io::Result<()> {
        let anchor = env::current_exe()?;
        let lock = File::open(&anchor)?;
        lock.try_lock()?;
        // Drop the spawning Command (and its copy of the lease) before waiting.
        let child = sandbox(lock)
            .arg("--ro-bind")
            .arg(&anchor)
            .args(["/gpu.lock", "--chdir", "/tmp", "--"])
            .arg(fs::canonicalize("/bin/sh")?)
            .args([
                "-c",
                r#"
                exec 0</dev/null
                "$1" -s -n -E 75 5 5</gpu.lock
                test "$?" = 75 || exit 1
                test "$HF_HUB_OFFLINE$TRANSFORMERS_OFFLINE" = 11 || exit 2
                while read -r iface rest; do
                    case "$iface" in lo:|Inter-*|face) ;; *) exit 3 ;; esac
                done </proc/net/dev
                echo isolated
                kill -KILL "$$"
            "#,
                "worker",
            ])
            .arg(fs::canonicalize("/run/current-system/sw/bin/flock")?)
            .stdout(std::process::Stdio::piped())
            .spawn()?;
        let output = child.wait_with_output()?;
        assert_eq!(output.stdout, b"isolated\n", "{output:?}");
        assert!(!output.status.success());
        File::open(anchor)?.try_lock()?;
        Ok(())
    }
}
