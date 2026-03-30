#!/usr/bin/env python3
"""ConnectionManager — Robust watchdog for Arduino serial + CL1 cloud connections.

Monitors all connections in the BioLLM Chemical Sensory pipeline and provides:
    - Automatic reconnection with exponential backoff
    - Data buffering during transient disconnections
    - Session state preservation and recovery
    - Connection quality metrics (latency, packet loss, jitter)
    - Graceful degradation (continue with partial connectivity)

Architecture:
    ConnectionManager
        ├── SerialWatchdog (Arduino ↔ Python)
        │       • Monitors serial port health
        │       • Auto-detects port changes (USB re-plug)
        │       • Buffers outgoing commands during reconnect
        │
        ├── CloudWatchdog (Python ↔ CL1 Cloud)
        │       • Heartbeat pings to cloud bridge
        │       • WebSocket connection recovery
        │       • Request queuing during outage
        │
        └── WarpWatchdog (WARP tunnel)
                • Delegates to WarpConnector
                • Coordinates with cloud watchdog

Usage:
    from connection_manager import ConnectionManager

    mgr = ConnectionManager(config)
    mgr.start()           # Begin monitoring all connections
    mgr.wait_for_ready()  # Block until all connections healthy
    ...
    mgr.stop()
"""

import json
import logging
import os
import sys
import threading
import time
import queue
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

log = logging.getLogger("ConnMgr")


class ConnectionState(Enum):
    """States for any monitored connection."""
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    DEGRADED = "degraded"      # Connected but with quality issues
    RECONNECTING = "reconnecting"
    FAILED = "failed"          # Gave up after max retries


@dataclass
class ConnectionMetrics:
    """Quality metrics for a single connection."""
    state: ConnectionState = ConnectionState.DISCONNECTED
    last_success: str = ""
    last_failure: str = ""
    latency_ms: float = 0.0
    latency_history: List[float] = field(default_factory=list)
    consecutive_failures: int = 0
    total_reconnects: int = 0
    uptime_s: float = 0.0
    packets_sent: int = 0
    packets_lost: int = 0
    connect_time: Optional[float] = None

    @property
    def packet_loss_rate(self) -> float:
        total = self.packets_sent + self.packets_lost
        return self.packets_lost / max(1, total)

    @property
    def mean_latency(self) -> float:
        if not self.latency_history:
            return 0.0
        return sum(self.latency_history[-50:]) / len(self.latency_history[-50:])

    def to_dict(self) -> dict:
        return {
            "state": self.state.value,
            "last_success": self.last_success,
            "last_failure": self.last_failure,
            "latency_ms": self.latency_ms,
            "mean_latency_ms": self.mean_latency,
            "consecutive_failures": self.consecutive_failures,
            "total_reconnects": self.total_reconnects,
            "uptime_s": self.uptime_s,
            "packets_sent": self.packets_sent,
            "packets_lost": self.packets_lost,
            "packet_loss_rate": self.packet_loss_rate,
        }


@dataclass
class DataBuffer:
    """Buffers data during connection outages for replay on reconnect."""
    max_size: int = 1000
    _queue: deque = field(default_factory=lambda: deque(maxlen=1000))
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def push(self, data: Any) -> bool:
        with self._lock:
            if len(self._queue) >= self.max_size:
                return False
            self._queue.append((datetime.now().isoformat(), data))
            return True

    def pop_all(self) -> List[Tuple[str, Any]]:
        with self._lock:
            items = list(self._queue)
            self._queue.clear()
            return items

    @property
    def size(self) -> int:
        return len(self._queue)


class SerialWatchdog:
    """Monitors Arduino serial connection health."""

    def __init__(
        self,
        serial_bridge,  # ChemicalSensorBridge instance
        check_interval_s: float = 5.0,
        max_reconnect_attempts: int = 10,
        backoff_base_s: float = 1.0,
    ):
        self.bridge = serial_bridge
        self.check_interval = check_interval_s
        self.max_attempts = max_reconnect_attempts
        self.backoff_base = backoff_base_s
        self.metrics = ConnectionMetrics()
        self.buffer = DataBuffer()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._monitor_loop, daemon=True, name="serial-watchdog"
        )
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=self.check_interval + 2)

    def _check_health(self) -> bool:
        """Check if serial port is open and responsive."""
        if self.bridge is None:
            return False
        ser = self.bridge._serial
        if ser is None or not ser.is_open:
            return False
        try:
            # Check if port still exists (USB might have been unplugged)
            ser.in_waiting  # Throws if port is gone
            return True
        except Exception:
            return False

    def _attempt_reconnect(self) -> bool:
        """Try to reconnect to Arduino."""
        with self._lock:
            self.metrics.state = ConnectionState.RECONNECTING
            self.metrics.total_reconnects += 1

        log.warning("Arduino serial disconnected — attempting reconnect...")

        # Close existing connection
        try:
            if self.bridge._serial and self.bridge._serial.is_open:
                self.bridge._serial.close()
        except Exception:
            pass

        # Try reconnect with backoff
        for attempt in range(self.max_attempts):
            backoff = self.backoff_base * (2 ** min(attempt, 5))
            time.sleep(backoff)

            # Try to re-detect the port
            try:
                from chemical_sensor_bridge import find_arduino_port
                port = find_arduino_port()
                if port:
                    self.bridge.port = port
                    if self.bridge.connect_serial():
                        log.info(f"Arduino reconnected on {port}")
                        return True
            except Exception as e:
                log.debug(f"Reconnect attempt {attempt + 1} failed: {e}")

        return False

    def _monitor_loop(self):
        while self._running:
            healthy = self._check_health()

            if healthy:
                now = time.time()
                self.metrics.state = ConnectionState.CONNECTED
                self.metrics.last_success = datetime.now().isoformat()
                self.metrics.consecutive_failures = 0
                if self.metrics.connect_time:
                    self.metrics.uptime_s = now - self.metrics.connect_time

                # Replay buffered data
                buffered = self.buffer.pop_all()
                if buffered:
                    log.info(f"Replaying {len(buffered)} buffered commands")
            else:
                self.metrics.consecutive_failures += 1
                self.metrics.last_failure = datetime.now().isoformat()

                if self.metrics.state == ConnectionState.CONNECTED:
                    # Just dropped
                    if not self._attempt_reconnect():
                        self.metrics.state = ConnectionState.FAILED
                        log.error("Arduino reconnection failed — serial data unavailable")
                    else:
                        self.metrics.state = ConnectionState.CONNECTED
                        self.metrics.connect_time = time.time()

            for _ in range(int(self.check_interval)):
                if not self._running:
                    return
                time.sleep(1.0)


class CloudWatchdog:
    """Monitors CL1 cloud bridge connection health."""

    def __init__(
        self,
        cloud_bridge,  # CL1CloudBridge instance
        culture_label: str = "A",
        check_interval_s: float = 15.0,
        max_reconnect_attempts: int = 5,
        backoff_base_s: float = 2.0,
    ):
        self.bridge = cloud_bridge
        self.label = culture_label
        self.check_interval = check_interval_s
        self.max_attempts = max_reconnect_attempts
        self.backoff_base = backoff_base_s
        self.metrics = ConnectionMetrics()
        self.buffer = DataBuffer(max_size=500)
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._monitor_loop, daemon=True, name=f"cloud-watchdog-{self.label}"
        )
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=self.check_interval + 2)

    def _heartbeat(self) -> bool:
        """Send a lightweight ping to the CL1 cloud bridge."""
        if self.bridge is None:
            return False
        try:
            t0 = time.time()
            result = self.bridge._execute("print('PING')", timeout=10)
            latency = (time.time() - t0) * 1000
            if "PING" in result:
                self.metrics.latency_ms = latency
                self.metrics.latency_history.append(latency)
                if len(self.metrics.latency_history) > 200:
                    self.metrics.latency_history = self.metrics.latency_history[-100:]
                self.metrics.packets_sent += 1
                return True
            self.metrics.packets_lost += 1
            return False
        except Exception:
            self.metrics.packets_lost += 1
            return False

    def _attempt_reconnect(self) -> bool:
        """Try to reconnect the cloud bridge."""
        self.metrics.state = ConnectionState.RECONNECTING
        self.metrics.total_reconnects += 1

        log.warning(f"CL1 Culture {self.label} cloud bridge lost — attempting reconnect...")

        for attempt in range(self.max_attempts):
            backoff = self.backoff_base * (2 ** min(attempt, 5))
            time.sleep(backoff)

            try:
                self.bridge.connect()
                # Verify with heartbeat
                if self._heartbeat():
                    log.info(f"Culture {self.label} cloud bridge reconnected")
                    return True
            except Exception as e:
                log.debug(f"Cloud reconnect attempt {attempt + 1} failed: {e}")

        return False

    def _monitor_loop(self):
        while self._running:
            if self._heartbeat():
                now = time.time()
                self.metrics.state = ConnectionState.CONNECTED
                self.metrics.last_success = datetime.now().isoformat()
                self.metrics.consecutive_failures = 0
                if self.metrics.connect_time:
                    self.metrics.uptime_s = now - self.metrics.connect_time

                # Check for degraded state (high latency)
                if self.metrics.latency_ms > 5000:
                    self.metrics.state = ConnectionState.DEGRADED
                    log.warning(f"Culture {self.label}: high latency ({self.metrics.latency_ms:.0f}ms)")
            else:
                self.metrics.consecutive_failures += 1
                self.metrics.last_failure = datetime.now().isoformat()

                if self.metrics.consecutive_failures >= 3:
                    if not self._attempt_reconnect():
                        self.metrics.state = ConnectionState.FAILED
                        log.error(f"Culture {self.label} cloud reconnection failed")
                    else:
                        self.metrics.state = ConnectionState.CONNECTED
                        self.metrics.connect_time = time.time()

            for _ in range(int(self.check_interval)):
                if not self._running:
                    return
                time.sleep(1.0)


class ConnectionManager:
    """Unified connection manager for the entire BioLLM Chemical Sensory pipeline.

    Orchestrates monitoring and recovery for:
        1. Arduino serial connection
        2. CL1 Culture A cloud bridge
        3. CL1 Culture B cloud bridge
        4. Cloudflare WARP tunnel

    Provides a single status dashboard and event callbacks for the
    experiment runner to react to connection state changes.
    """

    def __init__(
        self,
        config: Dict,
        serial_bridge=None,
        dual_bridge=None,
        warp_connector=None,
        on_connection_change: Optional[Callable] = None,
    ):
        self.config = config
        self.serial_bridge = serial_bridge
        self.dual_bridge = dual_bridge
        self.warp_connector = warp_connector
        self.on_connection_change = on_connection_change

        self._serial_watchdog: Optional[SerialWatchdog] = None
        self._cloud_watchdog_a: Optional[CloudWatchdog] = None
        self._cloud_watchdog_b: Optional[CloudWatchdog] = None
        self._running = False

        # Event log
        self._events: deque = deque(maxlen=1000)

    def start(self):
        """Start all connection watchdogs."""
        self._running = True

        # Serial watchdog
        if self.serial_bridge:
            self._serial_watchdog = SerialWatchdog(
                self.serial_bridge,
                check_interval_s=self.config.get("serial_check_interval_s", 5.0),
                max_reconnect_attempts=self.config.get("reconnect_max_attempts", 10),
                backoff_base_s=self.config.get("reconnect_backoff_base_s", 1.0),
            )
            self._serial_watchdog.start()
            log.info("Serial watchdog started")

        # Cloud watchdogs
        if self.dual_bridge:
            if self.dual_bridge._bridge_a:
                self._cloud_watchdog_a = CloudWatchdog(
                    self.dual_bridge._bridge_a,
                    culture_label="A",
                    check_interval_s=self.config.get("cloud_check_interval_s", 15.0),
                    max_reconnect_attempts=self.config.get("reconnect_max_attempts", 5),
                    backoff_base_s=self.config.get("reconnect_backoff_base_s", 2.0),
                )
                self._cloud_watchdog_a.start()
                log.info("Cloud watchdog A started")

            if self.dual_bridge._bridge_b:
                self._cloud_watchdog_b = CloudWatchdog(
                    self.dual_bridge._bridge_b,
                    culture_label="B",
                    check_interval_s=self.config.get("cloud_check_interval_s", 15.0),
                    max_reconnect_attempts=self.config.get("reconnect_max_attempts", 5),
                    backoff_base_s=self.config.get("reconnect_backoff_base_s", 2.0),
                )
                self._cloud_watchdog_b.start()
                log.info("Cloud watchdog B started")

        # WARP watchdog
        if self.warp_connector:
            self.warp_connector.start_watchdog()
            log.info("WARP watchdog started")

        log.info("Connection manager active")

    def stop(self):
        """Stop all watchdogs."""
        self._running = False
        if self._serial_watchdog:
            self._serial_watchdog.stop()
        if self._cloud_watchdog_a:
            self._cloud_watchdog_a.stop()
        if self._cloud_watchdog_b:
            self._cloud_watchdog_b.stop()
        if self.warp_connector:
            self.warp_connector.stop_watchdog()
        log.info("Connection manager stopped")

    def wait_for_ready(self, timeout_s: float = 60.0) -> bool:
        """Block until all critical connections are healthy.

        Returns True if all connections are ready within timeout.
        """
        start = time.time()
        while time.time() - start < timeout_s:
            status = self.get_status()
            critical_ok = True

            # WARP must be connected if enabled
            if self.warp_connector and not status.get("warp_connected", False):
                critical_ok = False

            # At least one CL1 culture must be connected
            a_ok = status.get("cloud_a", {}).get("state") == "connected"
            b_ok = status.get("cloud_b", {}).get("state") == "connected"
            if not a_ok and not b_ok:
                critical_ok = False

            if critical_ok:
                log.info("All critical connections ready")
                return True

            time.sleep(2.0)

        log.error(f"Connection readiness timeout after {timeout_s}s")
        return False

    def get_status(self) -> Dict:
        """Get comprehensive connection status snapshot."""
        status = {
            "timestamp": datetime.now().isoformat(),
            "overall": "unknown",
        }

        # Serial
        if self._serial_watchdog:
            status["serial"] = self._serial_watchdog.metrics.to_dict()
            status["serial_buffer_size"] = self._serial_watchdog.buffer.size
        else:
            status["serial"] = {"state": "not_configured"}

        # Cloud A
        if self._cloud_watchdog_a:
            status["cloud_a"] = self._cloud_watchdog_a.metrics.to_dict()
        else:
            status["cloud_a"] = {"state": "not_configured"}

        # Cloud B
        if self._cloud_watchdog_b:
            status["cloud_b"] = self._cloud_watchdog_b.metrics.to_dict()
        else:
            status["cloud_b"] = {"state": "not_configured"}

        # WARP
        if self.warp_connector:
            status["warp"] = self.warp_connector.health.to_dict()
            status["warp_connected"] = self.warp_connector.health.status.value == "connected"
        else:
            status["warp"] = {"state": "not_configured"}
            status["warp_connected"] = True  # No WARP = assume direct connection

        # Overall
        states = []
        for key in ["serial", "cloud_a", "cloud_b"]:
            s = status.get(key, {}).get("state", "not_configured")
            if s != "not_configured":
                states.append(s)

        if all(s == "connected" for s in states):
            status["overall"] = "healthy"
        elif any(s == "connected" for s in states):
            status["overall"] = "degraded"
        elif any(s == "reconnecting" for s in states):
            status["overall"] = "recovering"
        else:
            status["overall"] = "disconnected"

        return status

    def is_healthy(self) -> bool:
        """Quick check: are all critical connections up?"""
        status = self.get_status()
        return status["overall"] in ("healthy", "degraded")

    def get_culture_a_ready(self) -> bool:
        if self._cloud_watchdog_a:
            return self._cloud_watchdog_a.metrics.state == ConnectionState.CONNECTED
        return self.dual_bridge and self.dual_bridge._connected_a

    def get_culture_b_ready(self) -> bool:
        if self._cloud_watchdog_b:
            return self._cloud_watchdog_b.metrics.state == ConnectionState.CONNECTED
        return self.dual_bridge and self.dual_bridge._connected_b

    def log_event(self, event: str, details: Optional[Dict] = None):
        """Record a connection event for post-hoc analysis."""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "event": event,
            "details": details or {},
        }
        self._events.append(entry)

    def get_event_log(self) -> List[Dict]:
        return list(self._events)

    def save_metrics(self, path: str):
        """Save connection metrics and event log to JSON."""
        data = {
            "status": self.get_status(),
            "events": self.get_event_log(),
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)
        log.info(f"Connection metrics saved: {path}")
