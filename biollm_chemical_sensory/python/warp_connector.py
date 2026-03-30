#!/usr/bin/env python3
"""Cloudflare WARP Connector — Secure tunnel to CL1 cloud devices.

Manages Cloudflare WARP connectivity for accessing Cortical Labs CL1
biological neural cultures hosted in the Cortical Cloud. WARP provides
a zero-trust encrypted tunnel from this machine to the CL1 device
endpoints (*.device.cloud.corticallabs-test.com).

Architecture:
    Local Machine (this code)
        |  ← Cloudflare WARP tunnel (encrypted, zero-trust)
        v
    Cortical Cloud Gateway
        |
        v
    CL1 Device (e.g. cl1-2544-144)
        |
        v
    Jupyter Kernel (Python runtime on CL1 hardware)
        |
        v
    Biological Neural Network (MEA, 64 electrodes)

WARP must be running and connected for any CL1 cloud bridge operations.
This module verifies connectivity, monitors tunnel health, and provides
automatic recovery if the tunnel drops during an experiment.

Usage:
    from warp_connector import WarpConnector

    warp = WarpConnector()
    warp.ensure_connected()          # Verify + connect if needed
    warp.verify_cl1_reachable(host)  # Test CL1 endpoint access
    warp.start_watchdog()            # Background health monitor
"""

import json
import logging
import os
import re
import socket
import subprocess
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple

log = logging.getLogger("WarpConnector")


class WarpStatus(Enum):
    """Cloudflare WARP connection states."""
    CONNECTED = "connected"
    CONNECTING = "connecting"
    DISCONNECTED = "disconnected"
    DISABLED = "disabled"
    REGISTRATION_MISSING = "registration_missing"
    NOT_INSTALLED = "not_installed"
    ERROR = "error"


@dataclass
class WarpHealth:
    """Health snapshot of the WARP tunnel."""
    status: WarpStatus = WarpStatus.DISCONNECTED
    timestamp: str = ""
    latency_ms: float = 0.0
    cl1_reachable: bool = False
    cl1_latency_ms: float = 0.0
    warp_ip: str = ""
    account_type: str = ""
    protocol: str = ""
    consecutive_failures: int = 0
    last_reconnect: str = ""
    uptime_s: float = 0.0

    def to_dict(self) -> dict:
        return {
            "status": self.status.value,
            "timestamp": self.timestamp,
            "latency_ms": self.latency_ms,
            "cl1_reachable": self.cl1_reachable,
            "cl1_latency_ms": self.cl1_latency_ms,
            "warp_ip": self.warp_ip,
            "account_type": self.account_type,
            "protocol": self.protocol,
            "consecutive_failures": self.consecutive_failures,
            "last_reconnect": self.last_reconnect,
            "uptime_s": self.uptime_s,
        }


# WARP CLI binary locations (macOS)
WARP_CLI_PATHS = [
    "/usr/local/bin/warp-cli",
    "/opt/homebrew/bin/warp-cli",
    "/Applications/Cloudflare WARP.app/Contents/Resources/warp-cli",
]


def _find_warp_cli() -> Optional[str]:
    """Find the warp-cli binary on the system."""
    for path in WARP_CLI_PATHS:
        if os.path.isfile(path):
            return path
    # Try PATH
    try:
        result = subprocess.run(
            ["which", "warp-cli"], capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
    return None


def _run_warp_cli(*args, timeout: float = 10.0) -> Tuple[int, str, str]:
    """Execute a warp-cli command. Returns (returncode, stdout, stderr)."""
    cli = _find_warp_cli()
    if cli is None:
        return -1, "", "warp-cli not found"
    try:
        result = subprocess.run(
            [cli] + list(args),
            capture_output=True, text=True, timeout=timeout,
        )
        return result.returncode, result.stdout.strip(), result.stderr.strip()
    except subprocess.TimeoutExpired:
        return -2, "", "warp-cli command timed out"
    except FileNotFoundError:
        return -1, "", "warp-cli not found"


class WarpConnector:
    """Manages Cloudflare WARP tunnel for CL1 cloud access.

    Provides connection management, health monitoring, and automatic
    recovery for the WARP tunnel that bridges this machine to the
    Cortical Labs cloud infrastructure.
    """

    def __init__(
        self,
        cl1_hosts: Optional[List[str]] = None,
        check_interval_s: float = 30.0,
        max_reconnect_attempts: int = 5,
        reconnect_backoff_base_s: float = 2.0,
        on_status_change: Optional[Callable[[WarpStatus, WarpStatus], None]] = None,
    ):
        self.cl1_hosts = cl1_hosts or []
        self.check_interval = check_interval_s
        self.max_reconnect_attempts = max_reconnect_attempts
        self.backoff_base = reconnect_backoff_base_s
        self.on_status_change = on_status_change

        self.health = WarpHealth()
        self._watchdog_thread: Optional[threading.Thread] = None
        self._watchdog_running = False
        self._connect_time: Optional[float] = None
        self._latency_history: List[float] = []
        self._lock = threading.Lock()

    # ─── Status Queries ───────────────────────────────────────────────

    def get_status(self) -> WarpStatus:
        """Query current WARP connection status via warp-cli."""
        rc, stdout, stderr = _run_warp_cli("status")

        if rc == -1:
            return WarpStatus.NOT_INSTALLED

        output = (stdout + " " + stderr).lower()

        if "connected" in output and "disconnected" not in output:
            return WarpStatus.CONNECTED
        if "connecting" in output:
            return WarpStatus.CONNECTING
        if "disconnected" in output:
            return WarpStatus.DISCONNECTED
        if "disabled" in output:
            return WarpStatus.DISABLED
        if "registration" in output and "missing" in output:
            return WarpStatus.REGISTRATION_MISSING

        return WarpStatus.ERROR

    def get_settings(self) -> Dict:
        """Get WARP settings/configuration details."""
        rc, stdout, stderr = _run_warp_cli("settings")
        if rc != 0:
            return {"error": stderr or "Failed to get settings"}

        settings = {}
        for line in stdout.split("\n"):
            if ":" in line:
                key, _, value = line.partition(":")
                settings[key.strip()] = value.strip()
        return settings

    def get_account_info(self) -> Dict:
        """Get WARP account/team information."""
        rc, stdout, stderr = _run_warp_cli("account")
        if rc != 0:
            return {"error": stderr or "Failed to get account info"}

        info = {}
        for line in stdout.split("\n"):
            if ":" in line:
                key, _, value = line.partition(":")
                info[key.strip()] = value.strip()
        return info

    # ─── Connection Management ────────────────────────────────────────

    def connect(self) -> bool:
        """Activate WARP connection."""
        status = self.get_status()

        if status == WarpStatus.NOT_INSTALLED:
            log.error("Cloudflare WARP is not installed. Install from: "
                      "https://developers.cloudflare.com/warp-client/")
            return False

        if status == WarpStatus.REGISTRATION_MISSING:
            log.error("WARP not registered. Run: warp-cli registration new")
            return False

        if status == WarpStatus.CONNECTED:
            log.info("WARP already connected")
            self._connect_time = time.time()
            return True

        log.info("Activating WARP connection...")
        rc, stdout, stderr = _run_warp_cli("connect")

        # Wait for connection to establish
        for i in range(15):
            time.sleep(1)
            status = self.get_status()
            if status == WarpStatus.CONNECTED:
                self._connect_time = time.time()
                log.info("WARP connected successfully")
                return True
            if status == WarpStatus.CONNECTING:
                continue

        log.error(f"WARP connection failed after 15s. Status: {status.value}")
        return False

    def disconnect(self) -> bool:
        """Deactivate WARP connection."""
        rc, stdout, stderr = _run_warp_cli("disconnect")
        if rc == 0:
            log.info("WARP disconnected")
            self._connect_time = None
            return True
        log.warning(f"WARP disconnect may have failed: {stderr}")
        return False

    def ensure_connected(self) -> bool:
        """Verify WARP is connected, attempt connection if not.

        This is the primary method to call before any CL1 operations.
        Returns True if WARP is connected and ready.
        """
        status = self.get_status()

        if status == WarpStatus.CONNECTED:
            self.health.status = WarpStatus.CONNECTED
            return True

        log.warning(f"WARP not connected (status: {status.value}), attempting connection...")

        for attempt in range(self.max_reconnect_attempts):
            if self.connect():
                self.health.consecutive_failures = 0
                self.health.last_reconnect = datetime.now().isoformat()
                return True

            backoff = self.backoff_base * (2 ** attempt)
            log.warning(f"Connection attempt {attempt + 1} failed, retrying in {backoff:.0f}s...")
            time.sleep(backoff)

        log.error(f"Failed to connect WARP after {self.max_reconnect_attempts} attempts")
        self.health.consecutive_failures += 1
        return False

    # ─── CL1 Endpoint Verification ───────────────────────────────────

    def verify_cl1_reachable(self, host: str, port: int = 443, timeout: float = 5.0) -> bool:
        """Test whether a CL1 cloud endpoint is reachable through WARP.

        Args:
            host: CL1 hostname (e.g. "cl1-2544-144.device.cloud.corticallabs-test.com")
            port: TCP port to probe (443 for HTTPS/WSS)
            timeout: Connection timeout in seconds

        Returns:
            True if TCP connection succeeds (endpoint reachable)
        """
        t0 = time.time()
        try:
            sock = socket.create_connection((host, port), timeout=timeout)
            sock.close()
            latency = (time.time() - t0) * 1000
            log.info(f"CL1 reachable: {host}:{port} ({latency:.0f}ms)")
            self.health.cl1_reachable = True
            self.health.cl1_latency_ms = latency
            return True
        except (socket.timeout, socket.error, OSError) as e:
            latency = (time.time() - t0) * 1000
            log.warning(f"CL1 unreachable: {host}:{port} ({latency:.0f}ms) — {e}")
            self.health.cl1_reachable = False
            return False

    def verify_all_cl1_hosts(self) -> Dict[str, bool]:
        """Test reachability of all configured CL1 hosts."""
        results = {}
        for host in self.cl1_hosts:
            results[host] = self.verify_cl1_reachable(host)
        return results

    def measure_latency(self, host: str = "1.1.1.1", count: int = 3) -> float:
        """Measure WARP tunnel latency via ICMP ping to Cloudflare.

        Returns average latency in milliseconds, or -1 on failure.
        """
        try:
            result = subprocess.run(
                ["ping", "-c", str(count), "-W", "3", host],
                capture_output=True, text=True, timeout=count * 4,
            )
            if result.returncode == 0:
                match = re.search(r"avg.*?=\s*([\d.]+)", result.stdout)
                if match:
                    latency = float(match.group(1))
                    self.health.latency_ms = latency
                    self._latency_history.append(latency)
                    return latency
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pass
        return -1.0

    # ─── Health Check ─────────────────────────────────────────────────

    def check_health(self) -> WarpHealth:
        """Run a comprehensive health check of the WARP tunnel.

        Checks:
            1. WARP daemon status
            2. Tunnel latency
            3. CL1 endpoint reachability
            4. Connection uptime
        """
        with self._lock:
            self.health.timestamp = datetime.now().isoformat()
            self.health.status = self.get_status()

            if self.health.status == WarpStatus.CONNECTED:
                self.measure_latency()

                for host in self.cl1_hosts:
                    if self.verify_cl1_reachable(host):
                        break

                if self._connect_time:
                    self.health.uptime_s = time.time() - self._connect_time

                # Parse account info
                account = self.get_account_info()
                self.health.account_type = account.get("Account type", "unknown")

            return self.health

    # ─── Watchdog ─────────────────────────────────────────────────────

    def start_watchdog(self) -> None:
        """Start background thread that monitors WARP health and auto-reconnects.

        The watchdog checks WARP status at regular intervals and
        attempts reconnection if the tunnel drops. It also logs
        health metrics for post-hoc analysis.
        """
        if self._watchdog_running:
            log.warning("Watchdog already running")
            return

        self._watchdog_running = True
        self._watchdog_thread = threading.Thread(
            target=self._watchdog_loop,
            daemon=True,
            name="warp-watchdog",
        )
        self._watchdog_thread.start()
        log.info(f"WARP watchdog started (check every {self.check_interval}s)")

    def stop_watchdog(self) -> None:
        """Stop the watchdog thread."""
        self._watchdog_running = False
        if self._watchdog_thread and self._watchdog_thread.is_alive():
            self._watchdog_thread.join(timeout=self.check_interval + 2)
        log.info("WARP watchdog stopped")

    def _watchdog_loop(self) -> None:
        """Background monitoring loop."""
        while self._watchdog_running:
            try:
                old_status = self.health.status
                self.check_health()
                new_status = self.health.status

                # Status transition handling
                if old_status != new_status:
                    log.warning(f"WARP status changed: {old_status.value} → {new_status.value}")
                    if self.on_status_change:
                        try:
                            self.on_status_change(old_status, new_status)
                        except Exception as e:
                            log.warning(f"Status change callback error: {e}")

                    if new_status != WarpStatus.CONNECTED:
                        log.warning("WARP tunnel dropped — attempting reconnection...")
                        self.ensure_connected()

                # Periodic CL1 reachability check even when connected
                if new_status == WarpStatus.CONNECTED and self.cl1_hosts:
                    for host in self.cl1_hosts:
                        if not self.verify_cl1_reachable(host, timeout=3.0):
                            log.warning(f"CL1 {host} unreachable despite WARP connected")

            except Exception as e:
                log.error(f"Watchdog error: {e}")

            # Sleep in small increments so we can stop promptly
            for _ in range(int(self.check_interval)):
                if not self._watchdog_running:
                    return
                time.sleep(1.0)

    # ─── Pre-flight Checks ───────────────────────────────────────────

    def preflight_check(self, cl1_hosts: Optional[List[str]] = None) -> Dict:
        """Run complete pre-flight verification before an experiment.

        Checks everything needed for a successful CL1 session:
            1. WARP installed
            2. WARP connected
            3. Tunnel latency acceptable
            4. All CL1 hosts reachable
            5. Account/team properly configured

        Returns a dict with pass/fail for each check and overall status.
        """
        hosts = cl1_hosts or self.cl1_hosts
        checks = {
            "warp_installed": False,
            "warp_connected": False,
            "latency_ok": False,
            "latency_ms": -1.0,
            "cl1_hosts": {},
            "all_hosts_reachable": False,
            "account_configured": False,
            "overall_pass": False,
        }

        log.info("Running WARP pre-flight checks...")

        # 1. WARP installed
        cli = _find_warp_cli()
        checks["warp_installed"] = cli is not None
        if not checks["warp_installed"]:
            log.error("FAIL: Cloudflare WARP not installed")
            return checks
        log.info("  [PASS] WARP CLI found")

        # 2. Connected (or connect)
        checks["warp_connected"] = self.ensure_connected()
        if not checks["warp_connected"]:
            log.error("FAIL: Cannot establish WARP connection")
            return checks
        log.info("  [PASS] WARP connected")

        # 3. Latency
        latency = self.measure_latency()
        checks["latency_ms"] = latency
        checks["latency_ok"] = 0 < latency < 200
        if checks["latency_ok"]:
            log.info(f"  [PASS] Tunnel latency: {latency:.0f}ms")
        else:
            log.warning(f"  [WARN] Tunnel latency: {latency:.0f}ms (high or unmeasurable)")

        # 4. CL1 hosts
        all_reachable = True
        for host in hosts:
            reachable = self.verify_cl1_reachable(host)
            checks["cl1_hosts"][host] = reachable
            if reachable:
                log.info(f"  [PASS] CL1 reachable: {host}")
            else:
                log.error(f"  [FAIL] CL1 unreachable: {host}")
                all_reachable = False
        checks["all_hosts_reachable"] = all_reachable or len(hosts) == 0

        # 5. Account
        account = self.get_account_info()
        checks["account_configured"] = "error" not in account
        if checks["account_configured"]:
            log.info(f"  [PASS] Account: {account.get('Account type', 'configured')}")

        # Overall
        checks["overall_pass"] = (
            checks["warp_installed"]
            and checks["warp_connected"]
            and checks["all_hosts_reachable"]
        )

        status = "PASS" if checks["overall_pass"] else "FAIL"
        log.info(f"Pre-flight: {status}")
        return checks

    # ─── Convenience ──────────────────────────────────────────────────

    def get_latency_stats(self) -> Dict:
        """Return latency statistics from monitoring history."""
        if not self._latency_history:
            return {"mean": 0, "min": 0, "max": 0, "std": 0, "samples": 0}
        import numpy as np
        arr = np.array(self._latency_history[-100:])
        return {
            "mean": float(np.mean(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "std": float(np.std(arr)),
            "samples": len(arr),
        }

    def __enter__(self):
        self.ensure_connected()
        return self

    def __exit__(self, *args):
        self.stop_watchdog()

    def __repr__(self) -> str:
        return f"WarpConnector(status={self.health.status.value}, hosts={self.cl1_hosts})"
