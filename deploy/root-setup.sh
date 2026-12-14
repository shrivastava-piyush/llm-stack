#!/usr/bin/env bash
# llm-stack build step 1: everything that needs root. Run once:  sudo bash deploy/root-setup.sh
# Safe to re-run (each step checks before changing). Prints a summary at the end.
#
#  1. packages: CUDA toolkit (GPU build of llama.cpp), ninja, ccache, nvme-cli, sqlite3,
#     NVIDIA Container Toolkit (GPU inside Docker)
#  2. no automatic NVIDIA / kernel updates (unattended-upgrades blacklist)
#  3. journald capped at 2 GB
#  4. GPU power cap 200 W at every boot (systemd unit; change in /etc/default/gpu-power-cap)
#  5. Docker GPU runtime
#  6. hardware watchdog (sp5100_tco) + systemd watchdog, only if the chipset supports it
#  7. read-only checks: NVMe SMART, SSH password login
set -euo pipefail

[[ $EUID -eq 0 ]] || { echo "run with sudo: sudo bash $0"; exit 1; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUMMARY=()
note() { echo -e "\n== $*"; }
done_() { SUMMARY+=("$*"); echo "   -> $*"; }

note "1/7 packages"
# NVIDIA Container Toolkit repo (official steps). Repairs an empty list/keyring from an earlier attempt.
KEYRING=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
LIST=/etc/apt/sources.list.d/nvidia-container-toolkit.list
if [[ ! -s $KEYRING || ! -s $LIST ]]; then
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | gpg --dearmor --yes -o "$KEYRING"
  curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed "s#deb https://#deb [signed-by=$KEYRING] https://#g" > "$LIST"
  done_ "NVIDIA Container Toolkit apt repo set up"
fi
apt-get update -q
DEBIAN_FRONTEND=noninteractive apt-get install -y -q \
  nvidia-cuda-toolkit ninja-build ccache nvme-cli sqlite3 nvidia-container-toolkit
NVCC_VER=$(nvcc --version 2>/dev/null | tail -2 | head -1 || true)
CTK_VER=$(nvidia-ctk --version 2>/dev/null | head -1 || true)
done_ "packages installed: ${NVCC_VER:-nvcc ?}; ${CTK_VER:-nvidia-ctk ?}"

note "2/7 no automatic NVIDIA / kernel updates"
cat > /etc/apt/apt.conf.d/51llm-stack-no-auto-gpu-kernel <<'CONF'
// llm-stack: NVIDIA driver and kernel are updated by hand (monthly), never automatically.
Unattended-Upgrade::Package-Blacklist {
    "nvidia-";
    "libnvidia-";
    "linux-";
};
CONF
done_ "unattended-upgrades skips nvidia-*, libnvidia-*, linux-*"

note "3/7 journald cap"
mkdir -p /etc/systemd/journald.conf.d
printf '[Journal]\nSystemMaxUse=2G\n' > /etc/systemd/journald.conf.d/50-llm-stack.conf
systemctl restart systemd-journald
journalctl --vacuum-size=2G -q || true
done_ "journald max 2 GB (now $(journalctl --disk-usage | grep -o '[0-9.]*[KMGT]' | head -1))"

note "4/7 GPU power cap"
install -m 0644 "$HERE/systemd/gpu-power-cap.service" /etc/systemd/system/gpu-power-cap.service
[[ -f /etc/default/gpu-power-cap ]] || echo "POWER_LIMIT_W=200" > /etc/default/gpu-power-cap
systemctl daemon-reload
systemctl enable --now gpu-power-cap.service
systemctl restart gpu-power-cap.service
done_ "GPU power limit now $(nvidia-smi --query-gpu=power.limit --format=csv,noheader) (boot service enabled)"

note "5/7 Docker GPU runtime"
nvidia-ctk runtime configure --runtime=docker
if [[ -z "$(docker ps -q)" ]]; then
  systemctl restart docker
  done_ "Docker GPU runtime configured, Docker restarted"
else
  done_ "Docker GPU runtime configured; containers running, so restart Docker later: sudo systemctl restart docker"
fi

note "6/7 hardware watchdog"
if modprobe sp5100_tco 2>/dev/null && [[ -e /dev/watchdog0 ]]; then
  echo sp5100_tco > /etc/modules-load.d/llm-stack-watchdog.conf
  mkdir -p /etc/systemd/system.conf.d
  printf '[Manager]\nRuntimeWatchdogSec=60s\nRebootWatchdogSec=10min\n' > /etc/systemd/system.conf.d/50-llm-stack-watchdog.conf
  systemctl daemon-reexec
  done_ "hardware watchdog on: reboots if the system freezes for 60 s"
else
  modprobe -r sp5100_tco 2>/dev/null || true
  done_ "hardware watchdog NOT available on this chipset: skipped (software watchdog only, later)"
fi

note "7/7 read-only checks"
NVME=$(nvme list -o json 2>/dev/null | grep -o '"DevicePath" *: *"[^"]*"' | head -1 | cut -d'"' -f4 || true)
NVME=${NVME:-/dev/nvme0n1}
SMART=$(nvme smart-log "$NVME" 2>/dev/null | grep -E '^(critical_warning|temperature|percentage_used|media_errors)' | tr -s ' ' | paste -sd ';' || echo "unreadable")
done_ "NVMe SMART ($NVME): $SMART"
done_ "SSH: $(sshd -T 2>/dev/null | grep -E '^(passwordauthentication|permitrootlogin)' | paste -sd ', ' || echo 'sshd config unreadable')"

echo -e "\n===== summary ====="
printf ' - %s\n' "${SUMMARY[@]}"
echo "Done. Nothing here needs a reboot (the watchdog and power cap are active now)."
