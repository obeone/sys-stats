"""Tests for the metric collectors of :mod:`sys_stats.collectors`.

The collectors shell out to ``nvidia-smi`` and talk to the Ollama API, so every
test here replaces those boundaries with fakes. What matters is the parsing and
the degradation behaviour: a missing GPU or a dead Ollama must yield empty data,
never an exception, because ``/stats`` has no other error channel.
"""

import logging
import subprocess

import psutil
import pytest
import requests

from sys_stats import collectors


class _FakeCompletedProcess:
    """Minimal stand-in for :class:`subprocess.CompletedProcess`."""

    def __init__(self, stdout: str) -> None:
        self.stdout = stdout
        self.stderr = ""


def _fake_run(stdout: str):
    """Build a ``subprocess.run`` replacement returning a fixed stdout."""

    def _run(*args, **kwargs):
        return _FakeCompletedProcess(stdout)

    return _run


def _failing_run(stderr: str = "no devices", cmd: str = "nvidia-smi"):
    """Build a ``subprocess.run`` replacement raising ``CalledProcessError``.

    ``cmd`` only names the binary in the raised exception, which is what ends
    up in a failure report. It defaults to nvidia-smi because that is what
    most callers here simulate; the IPMI collectors pass "ipmitool" so their
    output does not claim a failure they did not have.
    """

    def _run(*args, **kwargs):
        raise subprocess.CalledProcessError(1, cmd, stderr=stderr)

    return _run


def _missing_binary_run(cmd: str = "nvidia-smi"):
    """Build a ``subprocess.run`` replacement raising ``FileNotFoundError``.

    Simulates a host where the named binary is simply not installed (no NVIDIA
    driver at all, or no ipmitool), as opposed to ``_failing_run`` which
    simulates the binary existing but the command failing.
    """

    def _run(*args, **kwargs):
        raise FileNotFoundError(2, "No such file or directory", cmd)

    return _run


class TestGetGpuFanAndPower:
    def test_parses_one_entry_per_gpu_index(self, monkeypatch):
        """The CSV output of nvidia-smi is keyed by GPU index."""
        monkeypatch.setattr(
            collectors.subprocess, "run", _fake_run("0, 25, 30.5\n1, 40, 120.0\n")
        )

        assert collectors.get_gpu_fan_and_power() == {
            0: {"fan_speed": 25.0, "power_draw": 30.5},
            1: {"fan_speed": 40.0, "power_draw": 120.0},
        }

    def test_skips_malformed_lines(self, monkeypatch):
        """Cards reporting ``N/A`` (laptop dGPUs, passive cards) are dropped, not fatal."""
        monkeypatch.setattr(
            collectors.subprocess, "run", _fake_run("0, N/A, 30.5\n1, 40, 120.0\n")
        )

        assert list(collectors.get_gpu_fan_and_power()) == [1]

    def test_returns_empty_mapping_when_nvidia_smi_fails(self, monkeypatch):
        """A failing nvidia-smi degrades to no fan/power data at all."""
        monkeypatch.setattr(collectors.subprocess, "run", _failing_run())

        assert collectors.get_gpu_fan_and_power() == {}

    def test_returns_empty_mapping_when_nvidia_smi_is_absent(self, monkeypatch):
        """A missing ``nvidia-smi`` binary must degrade like a failing one.

        Regression guard: ``subprocess.run`` raises ``FileNotFoundError`` when
        the binary is not on ``PATH`` at all, which is a different exception
        than ``CalledProcessError``. The collector's contract (CLAUDE.md) is
        to degrade to ``{}``, not to propagate the exception.
        """
        monkeypatch.setattr(collectors.subprocess, "run", _missing_binary_run())

        assert collectors.get_gpu_fan_and_power() == {}

    def test_returns_empty_mapping_when_nvidia_smi_times_out(self, monkeypatch):
        """A wedged driver must degrade to ``{}`` instead of hanging the sampler.

        Regression guard: this collector runs inside the sampler's
        background thread (see CLAUDE.md), so an unbounded nvidia-smi call
        would freeze the cached snapshot for every consumer indefinitely.
        """
        monkeypatch.setattr(
            collectors.subprocess, "run", _timeout_run(cmd="nvidia-smi", timeout=3.0)
        )

        assert collectors.get_gpu_fan_and_power() == {}


class TestGetGpuProcesses:
    @pytest.fixture(autouse=True)
    def _stub_psutil_process(self, monkeypatch):
        """Resolve every PID to a fixed command line."""

        class _FakeProcess:
            def __init__(self, pid):
                self.pid = pid

            def cmdline(self):
                return ["python", "train.py"]

        monkeypatch.setattr(collectors.psutil, "Process", _FakeProcess)

    def test_converts_mib_to_bytes_and_sorts_by_usage(self, monkeypatch):
        """nvidia-smi reports MiB; ``/stats`` must expose bytes, biggest first."""
        monkeypatch.setattr(
            collectors.subprocess,
            "run",
            _fake_run(
                "GPU-aaa, 100, /usr/bin/python3, 512\n"
                "GPU-aaa, 200, /opt/ollama/ollama, 2048\n"
            ),
        )

        processes = collectors.get_gpu_processes()

        assert [p["pid"] for p in processes] == [200, 100]
        assert processes[0]["memory_used"] == 2048 * 1024 * 1024
        assert processes[0]["name"] == "ollama"
        assert processes[0]["cmdline"] == "python train.py"

    def test_honours_the_limit(self, monkeypatch):
        """Only the ``limit`` heaviest processes are returned."""
        monkeypatch.setattr(
            collectors.subprocess,
            "run",
            _fake_run("GPU-aaa, 1, a, 10\nGPU-aaa, 2, b, 20\nGPU-aaa, 3, c, 30\n"),
        )

        assert len(collectors.get_gpu_processes(limit=2)) == 2

    def test_falls_back_to_na_for_vanished_processes(self, monkeypatch):
        """A PID that died between nvidia-smi and psutil yields ``N/A``, not a crash."""

        def _raise(pid):
            raise psutil.NoSuchProcess(pid)

        monkeypatch.setattr(collectors.psutil, "Process", _raise)
        monkeypatch.setattr(
            collectors.subprocess, "run", _fake_run("GPU-aaa, 100, python3, 512\n")
        )

        assert collectors.get_gpu_processes()[0]["cmdline"] == "N/A"

    def test_returns_empty_list_when_nvidia_smi_fails(self, monkeypatch):
        """No GPU compute apps and a broken nvidia-smi look the same to callers.

        Both the UUID-aware query and the legacy one fail here, which is the
        only case where the whole list is given up.
        """
        monkeypatch.setattr(collectors.subprocess, "run", _failing_run())

        assert collectors.get_gpu_processes() == []

    def test_returns_empty_list_when_nvidia_smi_is_absent(self, monkeypatch):
        """A missing ``nvidia-smi`` binary must degrade like a failing one.

        Regression guard: ``subprocess.run`` raises ``FileNotFoundError`` on a
        host without the NVIDIA driver installed at all (e.g. macOS), a
        different exception than ``CalledProcessError``. The collector's
        contract (CLAUDE.md) is to degrade to ``[]``, not to propagate it.
        """
        monkeypatch.setattr(collectors.subprocess, "run", _missing_binary_run())

        assert collectors.get_gpu_processes() == []

    def test_returns_empty_list_when_nvidia_smi_times_out(self, monkeypatch):
        """A wedged driver must degrade to ``[]`` instead of hanging the sampler.

        Regression guard: :func:`sys_stats.collectors._query_compute_apps`
        runs inside the sampler's background thread, so an unbounded
        nvidia-smi call would freeze the cached snapshot for every consumer
        indefinitely while /stats and /panel kept serving stale data that
        looks perfectly fresh.
        """
        monkeypatch.setattr(
            collectors.subprocess, "run", _timeout_run(cmd="nvidia-smi", timeout=3.0)
        )

        assert collectors.get_gpu_processes() == []

    def test_skips_malformed_lines_without_dropping_the_batch(self, monkeypatch):
        """A truncated row costs its own line, not the other processes."""
        monkeypatch.setattr(
            collectors.subprocess,
            "run",
            _fake_run("GPU-aaa, 100\nGPU-aaa, 200, /usr/bin/python3, 512\n"),
        )

        processes = collectors.get_gpu_processes()

        assert [p["pid"] for p in processes] == [200]

    def test_resolves_the_gpu_index_through_the_uuid_mapping(self, monkeypatch):
        """The card of a compute app is only knowable through its UUID."""
        monkeypatch.setattr(
            collectors.subprocess,
            "run",
            _fake_run(
                "GPU-bbb, 200, /opt/ollama/ollama, 2048\n"
                "GPU-aaa, 100, /usr/bin/python3, 512\n"
            ),
        )

        processes = collectors.get_gpu_processes(
            uuid_to_index={"GPU-aaa": 0, "GPU-bbb": 1}
        )

        assert [(p["gpu_index"], p["gpu_uuid"]) for p in processes] == [
            (0, "GPU-aaa"),
            (1, "GPU-bbb"),
        ]

    def test_leaves_the_gpu_index_unresolved_without_a_mapping(self, monkeypatch):
        """Called on its own, the collector still reports the raw UUID."""
        monkeypatch.setattr(
            collectors.subprocess,
            "run",
            _fake_run("GPU-aaa, 100, /usr/bin/python3, 512\n"),
        )

        process = collectors.get_gpu_processes()[0]

        assert process["gpu_uuid"] == "GPU-aaa"
        assert process["gpu_index"] is None

    def test_leaves_the_gpu_index_unresolved_for_an_unknown_uuid(self, monkeypatch):
        """A UUID absent from the mapping is not an error, just an unknown card."""
        monkeypatch.setattr(
            collectors.subprocess,
            "run",
            _fake_run("GPU-zzz, 100, /usr/bin/python3, 512\n"),
        )

        assert collectors.get_gpu_processes(uuid_to_index={"GPU-aaa": 0})[0]["gpu_index"] is None

    def test_sorts_by_gpu_index_then_by_descending_memory(self, monkeypatch):
        """Processes of one card stay contiguous, heaviest first within the card."""
        monkeypatch.setattr(
            collectors.subprocess,
            "run",
            _fake_run(
                "GPU-bbb, 1, a, 4096\n"
                "GPU-aaa, 2, b, 512\n"
                "GPU-bbb, 3, c, 8192\n"
                "GPU-aaa, 4, d, 1024\n"
            ),
        )

        processes = collectors.get_gpu_processes(uuid_to_index={"GPU-aaa": 0, "GPU-bbb": 1})

        assert [p["pid"] for p in processes] == [4, 2, 3, 1]

    def test_pushes_unresolved_cards_last(self, monkeypatch):
        """``gpu_index`` is None for unknown cards, and None does not compare with int.

        Regression guard: a naive ``(gpu_index, -memory_used)`` key raises
        TypeError as soon as one row is unattributed.
        """
        monkeypatch.setattr(
            collectors.subprocess,
            "run",
            _fake_run(
                "GPU-zzz, 1, a, 8192\n"
                "GPU-aaa, 2, b, 512\n"
                "GPU-zzz, 3, c, 16384\n"
            ),
        )

        processes = collectors.get_gpu_processes(uuid_to_index={"GPU-aaa": 0})

        assert [p["pid"] for p in processes] == [2, 3, 1]

    def test_limit_selects_by_vram_before_grouping_by_gpu(self, monkeypatch):
        """The limit must select the heaviest processes across all cards.

        Regression guard: the sort used to key on ``gpu_index`` first and
        truncate to ``limit`` afterwards, so on a multi-GPU host the cutoff
        kept whichever cards sorted first by index and dropped heavier
        processes sitting on higher-numbered cards. Here GPU 1 (the
        higher-index card) carries the single heaviest process (an "ollama"
        job) among five lighter ones on GPU 0; it must survive a ``limit=5``
        truncation, and the surviving rows must still be grouped by card for
        display.
        """
        monkeypatch.setattr(
            collectors.subprocess,
            "run",
            _fake_run(
                "GPU-aaa, 1, small1, 100\n"
                "GPU-aaa, 2, small2, 200\n"
                "GPU-aaa, 3, small3, 300\n"
                "GPU-aaa, 4, small4, 400\n"
                "GPU-aaa, 5, small5, 500\n"
                "GPU-bbb, 6, ollama, 999999\n"
            ),
        )

        processes = collectors.get_gpu_processes(
            limit=5, uuid_to_index={"GPU-aaa": 0, "GPU-bbb": 1}
        )

        pids = [p["pid"] for p in processes]
        assert len(pids) == 5
        assert 6 in pids, "heaviest process, on the higher-index card, was truncated away"
        assert 1 not in pids, "the lightest process should have been dropped instead"
        # Rows of the same card stay contiguous, heaviest first within the card.
        assert pids == [5, 4, 3, 2, 6]

    def test_falls_back_to_the_legacy_query_when_gpu_uuid_is_rejected(self, monkeypatch):
        """An old driver rejects ``gpu_uuid``; losing the card beats losing the list."""
        queries = []

        def _run(args, **kwargs):
            queries.append(args[1])
            if "gpu_uuid" in args[1]:
                raise subprocess.CalledProcessError(
                    1, "nvidia-smi", stderr="Field gpu_uuid is not supported"
                )
            return _FakeCompletedProcess("100, /usr/bin/python3, 512\n")

        monkeypatch.setattr(collectors.subprocess, "run", _run)

        processes = collectors.get_gpu_processes(uuid_to_index={"GPU-aaa": 0})

        assert queries == [
            "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
            "--query-compute-apps=pid,process_name,used_memory",
        ]
        assert len(processes) == 1
        assert processes[0]["pid"] == 100
        assert processes[0]["gpu_uuid"] is None
        assert processes[0]["gpu_index"] is None
        assert processes[0]["memory_used"] == 512 * 1024 * 1024


class TestGetOllamaProcess:
    def test_returns_no_models_when_url_is_unset(self, monkeypatch):
        """Without ``OLLAMA_API_URL`` the panel stays empty and no request is made."""
        monkeypatch.setattr(collectors, "OLLAMA_API_URL", None)

        def _explode(*args, **kwargs):
            raise AssertionError("no HTTP call expected when OLLAMA_API_URL is unset")

        monkeypatch.setattr(collectors.requests, "get", _explode)

        assert collectors.get_ollama_process() == {"models": []}

    def test_queries_the_ps_endpoint_and_returns_the_payload(self, monkeypatch):
        """The collector hits ``/api/ps`` and passes the JSON straight through."""
        monkeypatch.setattr(collectors, "OLLAMA_API_URL", "http://ollama.example:11434")
        payload = {"models": [{"name": "llama3", "size": 42}]}
        called = {}

        class _FakeResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return payload

        def _get(url, timeout=None):
            called["url"] = url
            return _FakeResponse()

        monkeypatch.setattr(collectors.requests, "get", _get)

        assert collectors.get_ollama_process() == payload
        assert called["url"] == "http://ollama.example:11434/api/ps"

    def test_degrades_to_no_models_when_ollama_is_unreachable(self, monkeypatch):
        """A dead Ollama must not break the whole ``/stats`` response."""
        monkeypatch.setattr(collectors, "OLLAMA_API_URL", "http://ollama.example:11434")

        def _get(*args, **kwargs):
            raise requests.RequestException("connection refused")

        monkeypatch.setattr(collectors.requests, "get", _get)

        assert collectors.get_ollama_process() == {"models": []}


class TestGetLlamaSwapRunning:
    def test_returns_nothing_running_when_url_is_unset(self, monkeypatch):
        """Without ``LLAMA_SWAP_API_URL`` the panel stays empty and no request is made."""
        monkeypatch.setattr(collectors, "LLAMA_SWAP_API_URL", None)

        def _explode(*args, **kwargs):
            raise AssertionError("no HTTP call expected when LLAMA_SWAP_API_URL is unset")

        monkeypatch.setattr(collectors.requests, "get", _explode)

        assert collectors.get_llama_swap_running() == {"running": []}

    def test_queries_the_running_endpoint_and_returns_the_payload(self, monkeypatch):
        """The collector hits ``/running`` with a timeout and passes the JSON through."""
        monkeypatch.setattr(collectors, "LLAMA_SWAP_API_URL", "http://swap.example:8080")
        payload = {"running": [{"model": "qwen", "state": "ready", "cmd": "x", "ttl": 0}]}
        called = {}

        class _FakeResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return payload

        def _get(url, timeout=None):
            called["url"] = url
            called["timeout"] = timeout
            return _FakeResponse()

        monkeypatch.setattr(collectors.requests, "get", _get)

        assert collectors.get_llama_swap_running() == payload
        assert called["url"] == "http://swap.example:8080/running"
        assert called["timeout"] == 5

    def test_degrades_to_nothing_running_when_llama_swap_is_unreachable(self, monkeypatch):
        """A dead llama-swap must not break the whole ``/stats`` response."""
        monkeypatch.setattr(collectors, "LLAMA_SWAP_API_URL", "http://swap.example:8080")

        def _get(*args, **kwargs):
            raise requests.RequestException("connection refused")

        monkeypatch.setattr(collectors.requests, "get", _get)

        assert collectors.get_llama_swap_running() == {"running": []}

    def test_degrades_to_nothing_running_on_a_non_json_answer(self, monkeypatch):
        """An HTML error page or empty body must degrade, not raise."""
        monkeypatch.setattr(collectors, "LLAMA_SWAP_API_URL", "http://swap.example:8080")

        class _FakeResponse:
            def raise_for_status(self):
                return None

            def json(self):
                raise ValueError("Expecting value")

        monkeypatch.setattr(collectors.requests, "get", lambda *a, **k: _FakeResponse())

        assert collectors.get_llama_swap_running() == {"running": []}


class _FakeDcgmResponse:
    """Stand-in for a streamed ``requests.Response``, as ``_fetch_dcgm_text`` expects.

    Only the surface ``_fetch_dcgm_text`` actually touches: ``raise_for_status``,
    ``iter_content`` and ``close``. Splitting the body across two chunks (rather
    than yielding it whole) exercises the chunk-assembly path, not just a
    degenerate single-read case.
    """

    def __init__(self, body: bytes, status: int = 200) -> None:
        self._body = body
        self._status = status
        self.closed = False

    def raise_for_status(self) -> None:
        if self._status >= 400:
            raise requests.HTTPError(f"{self._status} error")

    def iter_content(self, chunk_size: int = 8192):
        midpoint = len(self._body) // 2
        if midpoint:
            yield self._body[:midpoint]
            yield self._body[midpoint:]
        else:
            yield self._body

    def close(self) -> None:
        self.closed = True


def _dcgm_sample_line(metric: str, gpu: str, value: str, **extra_labels: str) -> str:
    """Build one Prometheus exposition line matching dcgm-exporter's real shape.

    Verbatim label set from the sample line given for this feature:
    ``DCGM_FI_DEV_FB_FREE{gpu="0",UUID="GPU-a9bc...",pci_bus_id="00000000:06:10.0",
    device="nvidia0",modelName="NVIDIA GeForce RTX 3090",hostname="bart-worker",
    container="dev",namespace="coder",pod="coder-..."} 24125``.
    """
    labels = {
        "gpu": gpu,
        "UUID": f"GPU-{gpu}aaa",
        "pci_bus_id": "00000000:06:10.0",
        "device": f"nvidia{gpu}",
        "modelName": "NVIDIA GeForce RTX 3090",
        "hostname": "bart-worker",
        "container": "dev",
        "namespace": "coder",
        "pod": "coder-1",
    }
    labels.update(extra_labels)
    label_str = ",".join(f'{k}="{v}"' for k, v in labels.items())
    return f"{metric}{{{label_str}}} {value}"


def _build_dcgm_body(rows: list[tuple[str, str, str, dict]]) -> bytes:
    """Assemble a full dcgm-exporter body from ``(metric, gpu, value, extra_labels)`` rows."""
    lines = ["# HELP DCGM_FI_DEV_GPU_UTIL GPU utilization (in %)", "# TYPE DCGM_FI_DEV_GPU_UTIL gauge"]
    for metric, gpu, value, extra in rows:
        lines.append(_dcgm_sample_line(metric, gpu, value, **extra))
    return ("\n".join(lines) + "\n").encode("utf-8")


#: A realistic two-GPU body. GPU 1 is the exact "used 0, free 24125 MiB"
#: measurement this feature's derived-total math is built around.
_REALISTIC_DCGM_BODY = _build_dcgm_body([
    ("DCGM_FI_DEV_GPU_UTIL", "0", "12", {}),
    ("DCGM_FI_DEV_GPU_UTIL", "1", "0", {}),
    ("DCGM_FI_DEV_FB_USED", "0", "451", {}),
    ("DCGM_FI_DEV_FB_USED", "1", "0", {}),
    ("DCGM_FI_DEV_FB_FREE", "0", "23674", {}),
    ("DCGM_FI_DEV_FB_FREE", "1", "24125", {}),
    ("DCGM_FI_DEV_GPU_TEMP", "0", "42", {}),
    ("DCGM_FI_DEV_GPU_TEMP", "1", "35", {}),
    ("DCGM_FI_DEV_POWER_USAGE", "0", "112.5", {}),
    ("DCGM_FI_DEV_POWER_USAGE", "1", "29", {}),
    ("DCGM_FI_DEV_FAN_SPEED", "0", "0", {}),
    ("DCGM_FI_DEV_FAN_SPEED", "1", "0", {}),
])


class TestGetDcgmGpus:
    """Tests for ``get_dcgm_gpus``, the dcgm-exporter Prometheus scraper."""

    def setup_method(self) -> None:
        collectors._reset_dcgm_breaker_for_tests()

    def teardown_method(self) -> None:
        collectors._reset_dcgm_breaker_for_tests()

    def test_parses_a_realistic_multi_gpu_body(self, monkeypatch):
        """Both GPUs come back with every field converted to the /panel shape."""
        monkeypatch.setattr(
            collectors.requests, "get", lambda *a, **kw: _FakeDcgmResponse(_REALISTIC_DCGM_BODY)
        )

        result = collectors.get_dcgm_gpus("http://10.50.0.106:30940/metrics")

        assert result == [
            {
                "i": 0,
                "n": "NVIDIA GeForce RTX 3090",
                "load": 12.0,
                "mem_used": 451 * 1024 * 1024,
                "mem_total": 24125 * 1024 * 1024,
                "mem_pct": pytest.approx(1.9, abs=0.05),
                "temp": 42.0,
                "fan": 0,
                "power": 112.5,
            },
            {
                "i": 1,
                "n": "NVIDIA GeForce RTX 3090",
                "load": 0.0,
                "mem_used": 0,
                "mem_total": 24125 * 1024 * 1024,
                "mem_pct": 0.0,
                "temp": 35.0,
                "fan": 0,
                "power": 29.0,
            },
        ]

    def test_derives_total_as_used_plus_free_not_the_nominal_capacity(self, monkeypatch):
        """GPU 1's total is the measured 24125 MiB, not the card's nominal 24576 MiB.

        The 451 MiB gap (24576 - 24125) is framebuffer the driver reserves
        for itself; DCGM exposes no total-memory metric at all, so this is
        the only total /panel can report, and it must not be rounded up to
        look like the marketing figure.
        """
        monkeypatch.setattr(
            collectors.requests, "get", lambda *a, **kw: _FakeDcgmResponse(_REALISTIC_DCGM_BODY)
        )

        result = collectors.get_dcgm_gpus("http://10.50.0.106:30940/metrics")

        gpu1 = next(g for g in result if g["i"] == 1)
        assert gpu1["mem_used"] == 0
        assert gpu1["mem_total"] == 24125 * 1024 * 1024
        assert gpu1["mem_total"] != 24576 * 1024 * 1024

    def test_ignores_every_label_except_gpu(self, monkeypatch):
        """Identical readings under wildly different pod/namespace/container labels
        must parse to the exact same output -- those labels describe whichever
        workload currently holds the device and move on their own (measured:
        GPU 1 held by ``coder`` then ``dockerd``, then both cards under
        ``coder``, with nothing redeployed in between).
        """
        # Same GPU, same readings, two unrelated sets of the labels this
        # parser must ignore -- modelled on the measured churn: GPU 1 seen
        # under a "coder" pod, later under a "dockerd" pod on a different
        # host label, with no redeploy in between.
        labels_coder = {"namespace": "coder", "pod": "coder-abc", "container": "dev"}
        labels_dockerd = {
            "namespace": "default",
            "pod": "dockerd-xyz",
            "container": "dockerd",
            "hostname": "other-host",
        }
        readings = [
            ("DCGM_FI_DEV_GPU_UTIL", "5"),
            ("DCGM_FI_DEV_FB_USED", "100"),
            ("DCGM_FI_DEV_FB_FREE", "24025"),
            ("DCGM_FI_DEV_GPU_TEMP", "40"),
            ("DCGM_FI_DEV_POWER_USAGE", "50"),
            ("DCGM_FI_DEV_FAN_SPEED", "0"),
        ]
        body_a = _build_dcgm_body([(metric, "1", value, labels_coder) for metric, value in readings])
        body_b = _build_dcgm_body(
            [(metric, "1", value, labels_dockerd) for metric, value in readings]
        )

        monkeypatch.setattr(
            collectors.requests, "get", lambda *a, **kw: _FakeDcgmResponse(body_a)
        )
        result_a = collectors.get_dcgm_gpus("http://10.50.0.106:30940/metrics")

        monkeypatch.setattr(
            collectors.requests, "get", lambda *a, **kw: _FakeDcgmResponse(body_b)
        )
        result_b = collectors.get_dcgm_gpus("http://10.50.0.106:30940/metrics")

        assert result_a == result_b

    def test_times_out_and_degrades_to_an_empty_list(self, monkeypatch):
        """A per-socket timeout must not raise past this function."""

        def _timeout(*args, **kwargs):
            raise requests.exceptions.ReadTimeout("timed out")

        monkeypatch.setattr(collectors.requests, "get", _timeout)

        assert collectors.get_dcgm_gpus("http://10.50.0.106:30940/metrics") == []

    def test_connection_refused_degrades_to_an_empty_list(self, monkeypatch):
        """A refused connection must not raise past this function either."""

        def _refused(*args, **kwargs):
            raise requests.exceptions.ConnectionError("connection refused")

        monkeypatch.setattr(collectors.requests, "get", _refused)

        assert collectors.get_dcgm_gpus("http://10.50.0.106:30940/metrics") == []

    def test_malformed_body_degrades_to_an_empty_list(self, monkeypatch):
        """A 200 OK body that is not Prometheus exposition format parses to nothing."""
        monkeypatch.setattr(
            collectors.requests,
            "get",
            lambda *a, **kw: _FakeDcgmResponse(b"<html>not metrics</html>"),
        )

        assert collectors.get_dcgm_gpus("http://10.50.0.106:30940/metrics") == []

    def test_breaker_opens_after_threshold_failures_and_closes_on_success(self, monkeypatch):
        """After ``_DCGM_BREAKER_THRESHOLD`` consecutive failures, further attempts
        are skipped without calling ``requests.get`` at all, until the backoff
        window elapses; the first success afterward closes the breaker again.
        """
        clock = {"now": 0.0}
        monkeypatch.setattr(collectors.time, "monotonic", lambda: clock["now"])

        call_count = {"n": 0}

        def _refused(*args, **kwargs):
            call_count["n"] += 1
            raise requests.exceptions.ConnectionError("connection refused")

        monkeypatch.setattr(collectors.requests, "get", _refused)

        for _ in range(collectors._DCGM_BREAKER_THRESHOLD):
            assert collectors.get_dcgm_gpus("http://10.50.0.106:30940/metrics") == []
        assert call_count["n"] == collectors._DCGM_BREAKER_THRESHOLD
        assert collectors._dcgm_breaker.consecutive_failures == collectors._DCGM_BREAKER_THRESHOLD

        # Breaker is open: an attempt inside the backoff window skips the
        # network call entirely.
        assert collectors.get_dcgm_gpus("http://10.50.0.106:30940/metrics") == []
        assert call_count["n"] == collectors._DCGM_BREAKER_THRESHOLD

        # Advance past the backoff window, then let the next attempt succeed.
        clock["now"] += collectors._DCGM_BREAKER_BASE_BACKOFF + 1
        monkeypatch.setattr(
            collectors.requests, "get", lambda *a, **kw: _FakeDcgmResponse(_REALISTIC_DCGM_BODY)
        )

        result = collectors.get_dcgm_gpus("http://10.50.0.106:30940/metrics")

        assert result != []
        assert collectors._dcgm_breaker.consecutive_failures == 0

        # Breaker closed: the very next attempt is allowed immediately, no
        # backoff window pending.
        assert collectors._dcgm_breaker.allow_attempt() is True


class TestTopProcesses:
    def test_cpu_ranking_is_sorted_and_limited(self, monkeypatch):
        """Processes come back sorted by CPU usage, truncated to ``limit``."""
        monkeypatch.setattr(
            collectors.psutil,
            "process_iter",
            lambda attrs: iter(
                [
                    _FakeProcInfo({"pid": 1, "name": "idle", "cpu_percent": 0.5, "cmdline": []}),
                    _FakeProcInfo(
                        {"pid": 2, "name": "busy", "cpu_percent": 90.0, "cmdline": ["busy", "--go"]}
                    ),
                ]
            ),
        )

        top = collectors.get_top_processes_by_cpu(limit=1)

        assert len(top) == 1
        assert top[0]["name"] == "busy"
        assert top[0]["cmdline"] == "busy --go"

    def test_cpu_ranking_reports_na_for_empty_cmdline(self, monkeypatch):
        """Kernel threads have no command line and must not render as an empty cell."""
        monkeypatch.setattr(
            collectors.psutil,
            "process_iter",
            lambda attrs: iter(
                [_FakeProcInfo({"pid": 1, "name": "kthreadd", "cpu_percent": 1.0, "cmdline": []})]
            ),
        )

        assert collectors.get_top_processes_by_cpu()[0]["cmdline"] == "N/A"

    def test_cpu_ranking_survives_unreadable_attributes(self, monkeypatch):
        """Regression: ``process_iter`` yields None for denied attributes.

        Sorting None against a float used to raise TypeError and turn the whole
        ``/stats`` response into a 500 on any unprivileged host (macOS, or a
        container started without ``pid: host`` and ``privileged``).
        """
        monkeypatch.setattr(
            collectors.psutil,
            "process_iter",
            lambda attrs: iter(
                [
                    _FakeProcInfo({"pid": 1, "name": "root-owned", "cpu_percent": None, "cmdline": None}),
                    _FakeProcInfo({"pid": 2, "name": "mine", "cpu_percent": 5.0, "cmdline": ["mine"]}),
                ]
            ),
        )

        top = collectors.get_top_processes_by_cpu()

        assert [p["name"] for p in top] == ["mine", "root-owned"]
        assert top[1]["cpu_percent"] == 0.0
        assert top[1]["cmdline"] == "N/A"

    def test_memory_ranking_survives_unreadable_attributes(self, monkeypatch):
        """Regression: a None ``memory_info`` must not raise AttributeError."""
        monkeypatch.setattr(
            collectors.psutil,
            "process_iter",
            lambda attrs: iter(
                [
                    _FakeProcInfo(
                        {
                            "pid": 1,
                            "name": "root-owned",
                            "memory_percent": None,
                            "memory_info": None,
                            "cmdline": None,
                        }
                    ),
                ]
            ),
        )

        top = collectors.get_top_processes_by_memory()

        assert top[0]["memory_usage"] == 0
        assert top[0]["memory_percent"] == 0.0

    def test_memory_ranking_exposes_rss_in_bytes(self, monkeypatch):
        """``memory_usage`` is the RSS in bytes, ranked by percentage."""
        monkeypatch.setattr(
            collectors.psutil,
            "process_iter",
            lambda attrs: iter(
                [
                    _FakeProcInfo(
                        {
                            "pid": 1,
                            "name": "small",
                            "memory_percent": 1.0,
                            "memory_info": _FakeMemoryInfo(1024),
                            "cmdline": ["small"],
                        }
                    ),
                    _FakeProcInfo(
                        {
                            "pid": 2,
                            "name": "large",
                            "memory_percent": 50.0,
                            "memory_info": _FakeMemoryInfo(4096),
                            "cmdline": ["large"],
                        }
                    ),
                ]
            ),
        )

        top = collectors.get_top_processes_by_memory()

        assert [p["name"] for p in top] == ["large", "small"]
        assert top[0]["memory_usage"] == 4096


class _FakeSensorEntry:
    """Stand-in for a ``psutil.shwtemp``/``sfan`` namedtuple entry."""

    def __init__(self, label: str, current: float | None) -> None:
        self.label = label
        self.current = current


class TestGetTemperatures:
    def test_sorts_entries_by_name(self, monkeypatch):
        """Regression guard: psutil returns its sensor mapping unsorted.

        Measured on the target host, ``k10temp`` came back as Tctl, Tccd8,
        Tccd1 ... Tccd7 -- neither alphabetical nor numeric. A wall-mounted
        display renders these positionally, so an unsorted mapping fed in
        must still come out sorted, or rows would swap places on screen
        between refreshes even though nothing physically changed.

        Do not delete this test on the grounds that psutil "obviously"
        orders its output: the observation above says it does not.
        """
        monkeypatch.setattr(
            collectors.psutil,
            "sensors_temperatures",
            lambda: {
                "zzz_chip": [_FakeSensorEntry("core0", 50.0)],
                "aaa_chip": [_FakeSensorEntry("core0", 40.0)],
            },
            raising=False,
        )

        entries = collectors.get_temperatures()

        assert [e["n"] for e in entries] == ["aaa_chip/core0", "zzz_chip/core0"]

    def test_falls_back_to_chip_and_index_for_empty_labels(self, monkeypatch):
        """Multiple unlabeled probes on one chip must not collide on ``n``."""
        monkeypatch.setattr(
            collectors.psutil,
            "sensors_temperatures",
            lambda: {"k10temp": [_FakeSensorEntry("", 30.0), _FakeSensorEntry("", 40.0)]},
            raising=False,
        )

        entries = collectors.get_temperatures()

        assert [e["n"] for e in entries] == ["k10temp/0", "k10temp/1"]

    def test_skips_entries_with_no_reading(self, monkeypatch):
        """A None ``current`` must be skipped, not crash on ``round(None, 1)``."""
        monkeypatch.setattr(
            collectors.psutil,
            "sensors_temperatures",
            lambda: {"chip": [_FakeSensorEntry("core0", None), _FakeSensorEntry("core1", 55.0)]},
            raising=False,
        )

        assert collectors.get_temperatures() == [{"n": "chip/core1", "c": 55.0}]

    def test_rounds_to_one_decimal(self, monkeypatch):
        """The temperature is rounded, not truncated or passed through raw."""
        monkeypatch.setattr(
            collectors.psutil,
            "sensors_temperatures",
            lambda: {"chip": [_FakeSensorEntry("core0", 44.567)]},
            raising=False,
        )

        assert collectors.get_temperatures() == [{"n": "chip/core0", "c": 44.6}]

    def test_returns_empty_list_when_sensors_temperatures_is_absent(self, monkeypatch):
        """``sensors_temperatures`` does not exist as an attribute on macOS.

        Regression guard: on macOS ``psutil.sensors_temperatures`` is
        missing entirely (accessing it raises ``AttributeError``), unlike
        Linux where it always exists but may return ``{}``. The collector
        must degrade to ``[]`` without raising, so the server stays
        smoke-testable locally per CLAUDE.md.
        """
        monkeypatch.delattr(collectors.psutil, "sensors_temperatures", raising=False)

        assert collectors.get_temperatures() == []


class TestGetFans:
    def test_sorts_entries_by_name(self, monkeypatch):
        """Same positional-stability contract as temperatures: re-sort every sample."""
        monkeypatch.setattr(
            collectors.psutil,
            "sensors_fans",
            lambda: {
                "zzz_chip": [_FakeSensorEntry("fan1", 1200)],
                "aaa_chip": [_FakeSensorEntry("fan1", 900)],
            },
            raising=False,
        )

        entries = collectors.get_fans()

        assert [e["n"] for e in entries] == ["aaa_chip/fan1", "zzz_chip/fan1"]

    def test_falls_back_to_chip_and_index_for_empty_labels(self, monkeypatch):
        """Multiple unlabeled fans on one chip must not collide on ``n``."""
        monkeypatch.setattr(
            collectors.psutil,
            "sensors_fans",
            lambda: {"nct6775": [_FakeSensorEntry("", 800), _FakeSensorEntry("", 1600)]},
            raising=False,
        )

        entries = collectors.get_fans()

        assert [e["n"] for e in entries] == ["nct6775/0", "nct6775/1"]

    def test_skips_entries_with_no_reading(self, monkeypatch):
        """A None ``current`` must be skipped, not crash converting to int."""
        monkeypatch.setattr(
            collectors.psutil,
            "sensors_fans",
            lambda: {"chip": [_FakeSensorEntry("fan1", None), _FakeSensorEntry("fan2", 1500)]},
            raising=False,
        )

        assert collectors.get_fans() == [{"n": "chip/fan2", "rpm": 1500}]

    def test_returns_empty_list_when_sensors_fans_is_absent(self, monkeypatch):
        """``sensors_fans`` does not exist as an attribute on macOS.

        Regression guard: same shape as get_temperatures's macOS gate.
        """
        monkeypatch.delattr(collectors.psutil, "sensors_fans", raising=False)

        assert collectors.get_fans() == []


def _timeout_run(cmd: str = "ipmitool", timeout: float = 5.0):
    """Build a ``subprocess.run`` replacement raising ``TimeoutExpired``.

    Simulates a wedged or unreachable BMC: ``ipmitool`` never returns
    within the caller's explicit ``timeout=``, as opposed to ``_failing_run``
    (binary runs, exits non-zero) or ``_missing_binary_run`` (binary absent).
    """

    def _run(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd, timeout)

    return _run


class TestGetIpmiFans:
    def test_parses_readable_sensors_sorted_by_name(self, monkeypatch):
        """Readable sensors are kept, sorted by ``n`` regardless of report order."""
        monkeypatch.setattr(
            collectors.subprocess,
            "run",
            _fake_run(
                "FAN2             | 32h | ok  |  7.1 | 6900 RPM\n"
                "FAN1             | 31h | ok  |  7.2 | 7100 RPM\n"
            ),
        )

        assert collectors.get_ipmi_fans() == [
            {"n": "ipmi/FAN1", "rpm": 7100},
            {"n": "ipmi/FAN2", "rpm": 6900},
        ]

    def test_omits_no_reading_sensors_instead_of_zero(self, monkeypatch):
        """A sensor the BMC cannot poll must be dropped, never published as 0 RPM.

        Regression guard: 0 RPM renders on the wall panel as a stopped-fan
        alarm, which is not what "No Reading" means.
        """
        monkeypatch.setattr(
            collectors.subprocess,
            "run",
            _fake_run(
                "FAN1             | 31h | ok  |  7.1 | 6300 RPM\n"
                "FANA             | 3Ah | ns  |  7.2 | No Reading\n"
                "FANB             | 3Bh | ns  |  7.3 | Disabled\n"
            ),
        )

        assert collectors.get_ipmi_fans() == [{"n": "ipmi/FAN1", "rpm": 6300}]

    def test_returns_empty_list_when_ipmitool_fails(self, monkeypatch):
        """A failing ipmitool (no BMC reachable) degrades to no fan data."""
        monkeypatch.setattr(collectors.subprocess, "run", _failing_run())

        assert collectors.get_ipmi_fans() == []

    def test_returns_empty_list_when_ipmitool_is_absent(self, monkeypatch):
        """A missing ``ipmitool`` binary must degrade like a failing one."""
        monkeypatch.setattr(collectors.subprocess, "run", _missing_binary_run())

        assert collectors.get_ipmi_fans() == []

    def test_returns_empty_list_when_ipmitool_times_out(self, monkeypatch):
        """A wedged BMC must degrade to ``[]`` instead of hanging the sampler."""
        monkeypatch.setattr(collectors.subprocess, "run", _timeout_run())

        assert collectors.get_ipmi_fans() == []

    def test_returns_empty_list_for_unrecognised_output(self, monkeypatch):
        """Output the parser cannot make sense of yields no entries, not a crash."""
        monkeypatch.setattr(collectors.subprocess, "run", _fake_run("not sensor data\n"))

        assert collectors.get_ipmi_fans() == []


class TestGetIpmiTemperatures:
    """Sibling of TestGetIpmiFans: same subprocess pattern, same degradation."""

    def test_parses_readable_sensors_sorted_by_name(self, monkeypatch):
        """Readable sensors are kept, sorted by ``n`` regardless of report order."""
        monkeypatch.setattr(
            collectors.subprocess,
            "run",
            _fake_run(
                "CPU2 Temp        | 32h | ok  |  3.2 | 41 degrees C\n"
                "CPU1 Temp        | 31h | ok  |  3.1 | 38 degrees C\n"
            ),
        )

        assert collectors.get_ipmi_temperatures() == [
            {"n": "ipmi/CPU1 Temp", "c": 38.0},
            {"n": "ipmi/CPU2 Temp", "c": 41.0},
        ]

    def test_rounds_the_reading_to_one_decimal(self, monkeypatch):
        """The reading is rounded exactly like get_temperatures's own ``c`` field."""
        monkeypatch.setattr(
            collectors.subprocess,
            "run",
            _fake_run("CPU1 Temp        | 31h | ok  |  3.1 | 38.04 degrees C\n"),
        )

        assert collectors.get_ipmi_temperatures() == [{"n": "ipmi/CPU1 Temp", "c": 38.0}]

    def test_omits_no_reading_sensors_instead_of_zero(self, monkeypatch):
        """A sensor the BMC cannot poll must be dropped, never published as 0degC.

        Regression guard: 0degC renders on the wall panel as a real (and
        alarming) reading, which is not what "No Reading" means.
        """
        monkeypatch.setattr(
            collectors.subprocess,
            "run",
            _fake_run(
                "CPU1 Temp        | 31h | ok  |  3.1 | 38 degrees C\n"
                "DIMM A1 Temp     | 3Ah | ns  |  3.2 | No Reading\n"
                "DIMM B1 Temp     | 3Bh | ns  |  3.3 | Disabled\n"
            ),
        )

        assert collectors.get_ipmi_temperatures() == [{"n": "ipmi/CPU1 Temp", "c": 38.0}]

    def test_returns_empty_list_when_ipmitool_fails(self, monkeypatch):
        """A failing ipmitool (no BMC reachable) degrades to no temperature data."""
        monkeypatch.setattr(collectors.subprocess, "run", _failing_run())

        assert collectors.get_ipmi_temperatures() == []

    def test_returns_empty_list_when_ipmitool_is_absent(self, monkeypatch):
        """A missing ``ipmitool`` binary must degrade like a failing one."""
        monkeypatch.setattr(collectors.subprocess, "run", _missing_binary_run())

        assert collectors.get_ipmi_temperatures() == []

    def test_returns_empty_list_when_ipmitool_times_out(self, monkeypatch):
        """A wedged BMC must degrade to ``[]`` instead of hanging the sampler."""
        monkeypatch.setattr(collectors.subprocess, "run", _timeout_run())

        assert collectors.get_ipmi_temperatures() == []

    def test_returns_empty_list_for_unrecognised_output(self, monkeypatch):
        """Output the parser cannot make sense of yields no entries, not a crash."""
        monkeypatch.setattr(collectors.subprocess, "run", _fake_run("not sensor data\n"))

        assert collectors.get_ipmi_temperatures() == []


def _ipmi_records_at_level(caplog: pytest.LogCaptureFixture, level: int) -> list[logging.LogRecord]:
    """Return the ``collectors`` logger's captured records at exactly one level.

    Filters out any record from an unrelated logger so counts stay accurate
    even if another module happens to log during the same ``caplog`` window.
    """
    return [
        record
        for record in caplog.records
        if record.name == collectors.logger.name and record.levelno == level
    ]


class TestIpmiFailureLogDamping:
    """Regression tests for the IPMI failure-log damping fix.

    Before the fix, ``_run_ipmitool_sdr_fan`` and ``_run_ipmitool_sdr_temperature``
    called ``logger.error``/``logger.warning`` unconditionally on every failure.
    Since the sampler polls both collectors on every pass regardless of hardware,
    a machine with no BMC (the common case) produced two ERROR lines every
    ``SYS_STATS_IPMI_INTERVAL`` seconds forever. The fix routes every failure
    through ``_log_ipmi_failure``, which reports a given failure reason once at
    its natural level and then at DEBUG for as long as it stays unchanged,
    re-escalating on a changed reason or a recovery followed by a repeat
    failure. Each test below asserts on record levels and counts only, never on
    exact log text, so a later wording change cannot break the suite.
    """

    def setup_method(self) -> None:
        """Clear damping state before each test, mirroring the DCGM breaker reset."""
        collectors._reset_ipmi_failure_log_for_tests()

    def teardown_method(self) -> None:
        """Clear damping state after each test so it cannot leak into the next."""
        collectors._reset_ipmi_failure_log_for_tests()

    def test_repeated_identical_fan_failure_logs_error_once_then_debug(self, monkeypatch, caplog):
        """Three consecutive identical failures produce exactly one ERROR record.

        Regression guard: the pre-fix code logged ERROR unconditionally on
        every call, which would have produced three ERROR records here instead
        of one.
        """
        monkeypatch.setattr(collectors.subprocess, "run", _failing_run("no BMC support", cmd="ipmitool"))

        with caplog.at_level(logging.DEBUG, logger=collectors.logger.name):
            for _ in range(3):
                assert collectors.get_ipmi_fans() == []

        assert len(_ipmi_records_at_level(caplog, logging.ERROR)) == 1
        assert len(_ipmi_records_at_level(caplog, logging.DEBUG)) == 2

    def test_changed_failure_reason_reescalates_to_error(self, monkeypatch, caplog):
        """A failure reason that changes after being damped logs ERROR again.

        Sequence: same reason twice (damped on the second call), then a
        different reason (must escalate). Regression guard: the pre-fix code
        would log ERROR on all three calls, giving three ERROR records instead
        of two.
        """
        with caplog.at_level(logging.DEBUG, logger=collectors.logger.name):
            monkeypatch.setattr(
                collectors.subprocess, "run", _failing_run("reason A", cmd="ipmitool")
            )
            assert collectors.get_ipmi_fans() == []
            assert collectors.get_ipmi_fans() == []

            monkeypatch.setattr(
                collectors.subprocess, "run", _failing_run("reason B", cmd="ipmitool")
            )
            assert collectors.get_ipmi_fans() == []

        assert len(_ipmi_records_at_level(caplog, logging.ERROR)) == 2

    def test_recovery_between_identical_failures_reescalates_to_error(self, monkeypatch, caplog):
        """A success between two identical failure streaks re-escalates the second streak.

        Sequence: fail twice with the same reason (damped on the second),
        succeed once (clearing the recorded failure), then fail twice more
        with that same original reason (escalates again on the first of the
        two, damped on the second). Regression guard: without
        ``_clear_ipmi_failure`` running on the success path, the post-recovery
        failures would stay damped and yield only one ERROR record instead of
        two; the pre-fix code (no damping at all) would instead yield four.
        """
        with caplog.at_level(logging.DEBUG, logger=collectors.logger.name):
            monkeypatch.setattr(
                collectors.subprocess, "run", _failing_run("bmc unreachable", cmd="ipmitool")
            )
            assert collectors.get_ipmi_fans() == []
            assert collectors.get_ipmi_fans() == []

            monkeypatch.setattr(
                collectors.subprocess,
                "run",
                _fake_run("FAN1             | 31h | ok  |  7.1 | 6300 RPM\n"),
            )
            assert collectors.get_ipmi_fans() == [{"n": "ipmi/FAN1", "rpm": 6300}]

            monkeypatch.setattr(
                collectors.subprocess, "run", _failing_run("bmc unreachable", cmd="ipmitool")
            )
            assert collectors.get_ipmi_fans() == []
            assert collectors.get_ipmi_fans() == []

        assert len(_ipmi_records_at_level(caplog, logging.ERROR)) == 2

    def test_fan_and_temperature_failures_are_damped_independently(self, monkeypatch, caplog):
        """A fan failure must not damp a temperature failure carrying the same message.

        Sequence: temperature fails twice with one reason (damped on the
        second), then fan fails once with that identical reason text. Because
        the two sensor kinds are tracked under separate keys, the fan failure
        must still log at ERROR. Regression guard: a single dict keyed only by
        message (collapsing the two sensor kinds) would wrongly damp the fan
        failure to DEBUG, and the pre-fix code (no damping at all) would yield
        three ERROR records instead of two.
        """
        monkeypatch.setattr(
            collectors.subprocess, "run", _failing_run("shared reason", cmd="ipmitool")
        )

        with caplog.at_level(logging.DEBUG, logger=collectors.logger.name):
            assert collectors.get_ipmi_temperatures() == []
            assert collectors.get_ipmi_temperatures() == []
            assert collectors.get_ipmi_fans() == []

        assert len(_ipmi_records_at_level(caplog, logging.ERROR)) == 2

    def test_timeout_logs_warning_not_error_and_is_damped_on_repeat(self, monkeypatch, caplog):
        """A wedged BMC logs WARNING, never ERROR, and repeats are damped the same way.

        Regression guard: damping must not promote severity, so the first
        timeout must stay at WARNING; and the pre-fix code logged WARNING
        unconditionally on every call, which would have produced two WARNING
        records here instead of one.
        """
        monkeypatch.setattr(collectors.subprocess, "run", _timeout_run(cmd="ipmitool"))

        with caplog.at_level(logging.DEBUG, logger=collectors.logger.name):
            assert collectors.get_ipmi_fans() == []
            assert collectors.get_ipmi_fans() == []

        assert _ipmi_records_at_level(caplog, logging.ERROR) == []
        assert len(_ipmi_records_at_level(caplog, logging.WARNING)) == 1
        assert len(_ipmi_records_at_level(caplog, logging.DEBUG)) == 1

    def test_missing_ipmitool_binary_is_damped_like_any_other_failure(self, monkeypatch, caplog):
        """The production case that motivated the fix: no BMC, ``ipmitool`` absent entirely.

        This is the everyday scenario the fix targets: a container without
        ``/dev/ipmi0``, a laptop, or a VM, where ``ipmitool`` is not even
        installed. Repeated calls must log ERROR once and then DEBUG.
        Regression guard: the pre-fix code logged ERROR unconditionally on
        every call, which is exactly the ~5,700-lines-a-day flood this fix
        eliminates; it would have produced three ERROR records here instead
        of one.
        """
        monkeypatch.setattr(collectors.subprocess, "run", _missing_binary_run(cmd="ipmitool"))

        with caplog.at_level(logging.DEBUG, logger=collectors.logger.name):
            for _ in range(3):
                assert collectors.get_ipmi_fans() == []

        assert len(_ipmi_records_at_level(caplog, logging.ERROR)) == 1
        assert len(_ipmi_records_at_level(caplog, logging.DEBUG)) == 2


class TestGetSwap:
    def test_returns_bytes_and_rounded_percent(self, monkeypatch):
        """Straight passthrough of psutil.swap_memory(), percent rounded."""

        class _FakeSwap:
            used = 1024
            total = 4096
            percent = 33.333

        monkeypatch.setattr(collectors.psutil, "swap_memory", lambda: _FakeSwap())

        assert collectors.get_swap() == {"used": 1024, "total": 4096, "pct": 33.3}


class TestGetPerCoreCpu:
    def test_returns_one_rounded_percentage_per_core(self, monkeypatch):
        """Each core's percentage is rounded to 1 decimal, order preserved."""
        monkeypatch.setattr(
            collectors.psutil,
            "cpu_percent",
            lambda interval=None, percpu=False: [12.345, 99.999] if percpu else 50.0,
        )

        assert collectors.get_per_core_cpu() == [12.3, 100.0]


class TestGetLoadAverage:
    def test_returns_the_triple_as_a_list(self, monkeypatch):
        """Straight passthrough of ``os.getloadavg()``, tupled into a list."""
        monkeypatch.setattr(collectors.os, "getloadavg", lambda: (0.5, 1.25, 2.0))

        assert collectors.get_load_average() == [0.5, 1.25, 2.0]

    def test_degrades_to_zeros_when_getloadavg_is_unsupported(self, monkeypatch):
        """``os.getloadavg()`` raises ``OSError`` on platforms without it (Windows).

        The /panel contract always needs three numbers, so this must
        degrade instead of letting the sampler's iteration fail.
        """

        def _raise():
            raise OSError("getloadavg() not supported")

        monkeypatch.setattr(collectors.os, "getloadavg", _raise)

        assert collectors.get_load_average() == [0.0, 0.0, 0.0]


class TestGetCpuFrequencyMhz:
    def test_returns_the_current_frequency_as_an_int(self, monkeypatch):
        """The current frequency is truncated to an int MHz value."""

        class _FakeFreq:
            current = 3400.7

        monkeypatch.setattr(collectors.psutil, "cpu_freq", lambda: _FakeFreq())

        assert collectors.get_cpu_frequency_mhz() == 3400

    def test_degrades_to_zero_when_cpu_freq_returns_none(self, monkeypatch):
        """``psutil.cpu_freq()`` returns ``None`` on some platforms."""
        monkeypatch.setattr(collectors.psutil, "cpu_freq", lambda: None)

        assert collectors.get_cpu_frequency_mhz() == 0

    def test_degrades_to_zero_when_current_is_none(self, monkeypatch):
        """A frequency object with no readable current value degrades too."""

        class _FakeFreq:
            current = None

        monkeypatch.setattr(collectors.psutil, "cpu_freq", lambda: _FakeFreq())

        assert collectors.get_cpu_frequency_mhz() == 0


class _FakeMemoryInfo:
    """Stand-in for the ``memory_info`` namedtuple exposed by psutil."""

    def __init__(self, rss: int) -> None:
        self.rss = rss


class _FakeProcInfo:
    """Stand-in for a :class:`psutil.Process` yielded by ``process_iter``."""

    def __init__(self, info: dict) -> None:
        self.info = info
