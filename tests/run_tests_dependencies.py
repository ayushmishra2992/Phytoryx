"""PHYTORYX dependency parity tests (standard library only; nothing is installed or downloaded).

requirements.txt (local setup, Docker) and pyproject.toml + uv.lock (Vercel build) must describe the same direct dependencies.
torch / torchvision are the one intended difference: they are not in requirements.txt (SETUP.bat and the Dockerfile install
them separately), so their pins are compared with the Dockerfile, and the lock must take them from the CPU-only PyTorch index.
Run: python tests/run_tests_dependencies.py
"""
import re
import sys
import tomllib
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEPARATE = ("torch", "torchvision")          # pinned in pyproject.toml and the Dockerfile, not in requirements.txt
CPU_INDEX = "https://download.pytorch.org/whl/cpu"
PIN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([0-9][A-Za-z0-9.+!-]*)$")
RESULTS = []


def text(name):
    return (ROOT / name).read_text(encoding="utf-8")


def canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def pins(lines, where):
    """Turn requirement strings into {name: version}; anything that is not one exact, unique pin is an error."""
    out = {}
    for line in lines:
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        m = PIN.match(line)
        assert m, f"{where}: not an exact 'name==version' pin: {line!r}"
        name = canonical(m.group(1))
        assert name not in out, f"{where}: {name} is listed twice"
        out[name] = m.group(2)
    return out


def parity_problems(requirements, project):
    """Differences between the two direct-dependency sets ({name: version} each)."""
    bad = []
    for name in SEPARATE:
        if name not in project:
            bad.append(f"{name} is missing from pyproject.toml")
        if name in requirements:
            bad.append(f"{name} must not be in requirements.txt (it is installed from a hardware-specific index)")
    rest = {k: v for k, v in project.items() if k not in SEPARATE}
    reqs = {k: v for k, v in requirements.items() if k not in SEPARATE}
    bad += [f"{k} is only in requirements.txt" for k in sorted(reqs.keys() - rest.keys())]
    bad += [f"{k} is only in pyproject.toml" for k in sorted(rest.keys() - reqs.keys())]
    bad += [f"{k}: requirements.txt has {reqs[k]}, pyproject.toml has {rest[k]}"
            for k in sorted(reqs.keys() & rest.keys()) if reqs[k] != rest[k]]
    return bad


def lock_problems(project, lock):
    """Check a parsed uv.lock against the direct pins: same names, same versions, torch from the CPU index, no CUDA."""
    bad = []
    packages = lock.get("package", [])
    roots = [p for p in packages if p.get("source", {}).get("virtual") == "."]
    if len(roots) != 1:
        return ["uv.lock has no single root project entry"]
    locked_direct = {canonical(d["name"]) for d in roots[0].get("dependencies", [])}
    if locked_direct != set(project):
        bad.append(f"direct dependencies differ: {sorted(locked_direct ^ set(project))}")
    recorded = {canonical(d["name"]): d.get("specifier") for d in roots[0].get("metadata", {}).get("requires-dist", [])}
    wanted = {k: f"=={v}" for k, v in project.items()}
    if recorded != wanted:
        diff = sorted(k for k in recorded.keys() | wanted.keys() if recorded.get(k) != wanted.get(k))
        bad.append(f"uv.lock is out of date with pyproject.toml for: {diff} (run `uv lock`)")
    for name, version in project.items():
        entries = [p for p in packages if canonical(p["name"]) == name]
        if not entries:
            bad.append(f"{name} is not locked")
            continue
        for p in entries:
            got = p["version"]
            if name not in SEPARATE:
                if got != version:
                    bad.append(f"{name}: pinned {version}, locked {got}")
                continue
            if p.get("source", {}).get("registry") != CPU_INDEX:
                bad.append(f"{name} {got} is not taken from the CPU-only PyTorch index")
            markers = p.get("resolution-markers", [])
            mac_only = bool(markers) and all(m == "sys_platform == 'darwin'" for m in markers)
            # macOS wheels carry no local tag (there is no CUDA build); every other platform must resolve to '+cpu'.
            if got != f"{version}+cpu" and not (mac_only and got == version):
                bad.append(f"{name}: expected {version}+cpu, locked {got}")
        if name in SEPARATE and not any(p["version"] == f"{version}+cpu" for p in entries):
            bad.append(f"{name}: no {version}+cpu build is locked (needed for Linux)")
    gpu = sorted({p["name"] for p in packages if canonical(p["name"]).startswith(("nvidia-", "cuda-")) or p["name"] == "triton"})
    if gpu:
        bad.append(f"GPU packages are locked: {gpu}")
    return bad


def requirements_pins():
    return pins(text("requirements.txt").splitlines(), "requirements.txt")


def pyproject():
    return tomllib.loads(text("pyproject.toml"))


def project_pins():
    return pins(pyproject()["project"]["dependencies"], "pyproject.toml")


def check(name, fn):
    try:
        fn()
        RESULTS.append(True)
        print(f"  PASS  {name}")
    except Exception:  # noqa: BLE001
        RESULTS.append(False)
        print(f"  FAIL  {name}\n{traceback.format_exc()}")


def t_parity():
    bad = parity_problems(requirements_pins(), project_pins())
    assert not bad, "\n".join(bad)


def t_dockerfile_torch():
    project = project_pins()
    for name in SEPARATE:
        found = set(re.findall(rf'(?<![\w-]){name}==([0-9][\w.+]*)', text("Dockerfile")))
        assert found == {project[name]}, f"{name}: Dockerfile has {sorted(found)}, pyproject.toml has {project[name]}"


def t_cpu_index_config():
    uv = pyproject()["tool"]["uv"]
    index = {i["name"]: i for i in uv["index"]}
    for name in SEPARATE:
        source = index[uv["sources"][name]["index"]]
        assert source["url"] == CPU_INDEX and source["explicit"] is True, source


def t_lock():
    bad = lock_problems(project_pins(), tomllib.loads(text("uv.lock")))
    assert not bad, "\n".join(bad)


def t_detects_mismatches():
    """The checks above must actually fail on wrong input (in-memory copies; no file is changed)."""
    reqs, proj = requirements_pins(), project_pins()
    assert parity_problems({**reqs, "numpy": "0.0.1"}, proj)
    assert parity_problems({**reqs, "extra-package": "1.0"}, proj)
    assert parity_problems({k: v for k, v in reqs.items() if k != "fastapi"}, proj)
    assert parity_problems(reqs, {k: v for k, v in proj.items() if k != "torch"})
    for bad_line in ("numpy>=2", "numpy", "numpy==2.*"):
        try:
            pins([bad_line], "fixture")
        except AssertionError:
            continue
        raise AssertionError(f"unpinned requirement accepted: {bad_line}")
    assert lock_problems({**proj, "numpy": "0.0.1"}, tomllib.loads(text("uv.lock")))
    lock = tomllib.loads(text("uv.lock"))
    for p in lock["package"]:
        if p["name"] == "torch":
            p["source"] = {"registry": "https://pypi.org/simple"}
    assert any("CPU-only" in m for m in lock_problems(proj, lock))
    lock = tomllib.loads(text("uv.lock"))
    lock["package"].append({"name": "nvidia-cuda-runtime", "version": "1", "source": {}})
    assert any("GPU packages" in m for m in lock_problems(proj, lock))


if __name__ == "__main__":
    print("PHYTORYX dependency parity tests")
    for n, f in [("requirements.txt and pyproject.toml pin the same direct dependencies", t_parity),
                 ("torch / torchvision pins match the Dockerfile", t_dockerfile_torch),
                 ("pyproject.toml takes torch / torchvision from the explicit CPU index", t_cpu_index_config),
                 ("uv.lock matches the pins; CPU-only torch; no GPU packages", t_lock),
                 ("mismatches are detected (negative fixtures)", t_detects_mismatches)]:
        check(n, f)
    failed = RESULTS.count(False)
    print(f"\n{len(RESULTS) - failed}/{len(RESULTS)} passed, {failed} failed")
    sys.exit(1 if failed else 0)
