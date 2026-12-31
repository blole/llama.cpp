#!/usr/bin/env python3

# A compiler launcher for nvcc that keeps what each of its steps makes
# (blole/thicket#674): CMAKE_CUDA_COMPILER_LAUNCHER=<this file>.
#
# ccache takes a file for changed when the preprocessor's output is, and that
# has a line number for every header, so one line in ggml-cuda's common.cuh
# compiles all its 174 files again, also when nothing of it reaches our cards'
# code: a constant, a comment, an #ifdef for AMD. Here:
#
# 1. a file none of whose headers changed gets its object right away;
# 2. otherwise it's preprocessed, as nvcc does, once for the host and once for
#    each card, and gets the object that the same text made before, whatever
#    the line numbers (__LINE__ is in the text itself by then);
# 3. otherwise nvcc's own steps run, as `nvcc --dryrun` lists them, but each
#    only if its input is new: cicc (the text to PTX), ptxas (the PTX to the
#    card's code), cudafe++ and g++. So a change that only adds a function
#    nothing here calls costs cicc but not ptxas.
#
# NVCC_CACHE_DIR says where (~/.cache/nvcc-cache), and NVCC_CACHE_LOG=<file> gets
# a line for each file and step.
#
# In a build directory of ninja's, before it has built anything:
#
#   nvcc-cache.py --share <target>...    # what has to be compiled, as JSON, in
#                                        # shares for several machines (#66)
#   nvcc-cache.py --compile <object>...  # only these

import fcntl
import functools
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import zlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CACHE = Path(os.environ.get("NVCC_CACHE_DIR") or Path.home() / ".cache/nvcc-cache")
LOG = os.environ.get("NVCC_CACHE_LOG")
# bump when what's kept, or what decides it, changes
FORMAT = "1"
# how many sets of headers to remember for one file
MANIFEST_ENTRIES = 20
# A file takes 10 to 250 s, beside three others on GitHub's 4 cores. Less than this
# in all isn't worth other machines, which need a minute to start
ALONE = 400
# what one more machine should have to do, and how many there may be: GitHub gives
# us 20 at once, for all builds together, and three more do what isn't CUDA
SHARE = 200
MACHINES = 11

# the preprocessor's line markers, and empty lines, which it leaves for what
# it took out
NOISE = re.compile(rb'^(?:#(?:line)? ?\d+(?: ".*)?|[ \t]*)\r?\n', re.M)
MARKER = re.compile(rb'^# \d+ "((?:[^"\\]|\\.)*)"', re.M)


def digest(*parts: bytes | str) -> str:
    total = hashlib.blake2b(FORMAT.encode(), digest_size=20)
    for part in parts:
        data = part.encode() if isinstance(part, str) else part
        total.update(b"%d:" % len(data))
        total.update(data)
    return total.hexdigest()


def slot(key: str) -> Path:
    return CACHE / key[:2] / key[2:]


def load(key: str) -> bytes | None:
    path = slot(key)
    try:
        data = zlib.decompress(path.read_bytes())
        os.utime(path)  # for --prune
        return data
    except (OSError, zlib.error):
        return None


def save(key: str, data: bytes) -> None:
    path = slot(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{os.getpid()}.{time.monotonic_ns()}")
    part.write_bytes(zlib.compress(data, 1))
    part.replace(path)


def log(*words: object) -> None:
    if LOG:
        with open(LOG, "a") as file:
            file.write(" ".join(map(str, words)) + "\n")


def meaning(text: bytes) -> bytes:
    """A preprocessed file without what doesn't reach the code"""
    return NOISE.sub(b"", text)


def option(args: list[str], name: str) -> str | None:
    return args[args.index(name) + 1] if name in args[:-1] else None


class Step:
    """One command of `nvcc --dryrun`"""

    def __init__(self, line: str, env: dict[str, str]) -> None:
        self.line = line
        self.env = env
        words = shlex.split(re.sub(r"\$(\w+)", lambda m: env.get(m[1], ""), line))
        self.tool = Path(words[0]).name
        self.words = words

    @property
    def preprocesses(self) -> bool:
        return self.tool in ("gcc", "g++") and "-E" in self.words

    def output(self) -> Path:
        return Path(option(self.words, "-o") or "")

    def run(self) -> None:
        result = subprocess.run(
            ["bash", "-c", self.line], env=self.env, stdin=subprocess.DEVNULL
        )
        if result.returncode != 0:
            sys.exit(result.returncode)


def plan(command: list[str], keep: Path) -> list[Step]:
    listed = subprocess.run(
        [*command, "--dryrun", "--keep", "--keep-dir", str(keep)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if listed.returncode != 0:
        sys.stderr.write(listed.stdout)
        sys.exit(listed.returncode)
    env = dict(os.environ)
    steps = []
    for line in listed.stdout.splitlines():
        if not line.startswith("#$ "):
            continue
        line = line[3:]
        if setting := re.match(r"(\w+)=(.*)$", line):
            value = setting[2].strip() if setting[1] != "_SPACE_" else " "
            env[setting[1]] = value
        elif not line.startswith(("--", "rm ")):
            steps.append(Step(line, env))
    return steps


def compiler(nvcc: str) -> str:
    """Which compilers these are, without running them"""
    top = Path(os.path.realpath(shutil.which(nvcc) or nvcc)).parent
    tools = [
        top / "nvcc",
        top / "../nvvm/bin/cicc",
        top / "cudafe++",
        top / "ptxas",
        Path(os.path.realpath(shutil.which("g++") or "g++")),
    ]
    return " ".join(f"{tool.name}={tool.stat().st_size}" for tool in tools)


@functools.cache
def file_digest(name: str) -> str:
    return digest(Path(name).read_bytes())


def headers_state(names: list[str]) -> str:
    """The contents of the headers, the system's by size only"""
    total = []
    for name in names:
        try:
            if name.startswith("/usr/"):
                total.append(f"{name} {os.stat(name).st_size}")
            else:
                total.append(f"{name} {file_digest(name)}")
        except OSError:
            total.append(f"{name} gone")
    return digest("\n".join(total))


def write_depfile(args: list[str], source: str, headers: list[str]) -> None:
    depfile = option(args, "-MF")
    if not depfile:
        return
    target = option(args, "-MT") or option(args, "-o") or ""
    names = [source, *(name for name in headers if name != source)]
    Path(depfile).write_text(
        target + ": " + " \\\n ".join(n.replace(" ", "\\ ") for n in names) + "\n"
    )


def cached(step: Step, key: str, outputs: list[Path], label: str) -> None:
    """Runs the step, or takes what it made before"""
    kept = [load(digest(key, str(n))) for n in range(len(outputs))]
    if all(data is not None for data in kept):
        for path, data in zip(outputs, kept):
            path.write_bytes(data or b"")
        log("step", step.tool, "hit", label)
        return
    start = time.monotonic()
    step.run()
    for n, path in enumerate(outputs):
        save(digest(key, str(n)), path.read_bytes())
    log("step", step.tool, f"{time.monotonic() - start:.1f}s", label)


def identify(command: list[str]) -> tuple[str, str]:
    tools = compiler(command[0])
    return tools, digest(tools, os.getcwd(), *command)


def build(command: list[str], source: str, out: Path, keep: Path) -> None:
    args = command[1:]
    label = Path(source).name
    tools, identity = identify(command)

    # 1. headers that are all as they were
    manifest_key = digest("manifest", identity)
    manifest = json.loads(load(manifest_key) or b"[]")
    for entry in manifest:
        if headers_state(entry["headers"]) == entry["state"]:
            if (data := load(entry["object"])) is not None:
                out.write_bytes(data)
                write_depfile(args, source, entry["headers"])
                log("file headers-hit", label)
                return

    # 2. the same text
    steps = plan(command, keep)
    first = [step for step in steps if step.preprocesses]
    if not first or not any(step.tool == "cicc" for step in steps):
        sys.exit(subprocess.run(command).returncode)
    with ThreadPoolExecutor() as pool:
        list(pool.map(Step.run, first))
    texts = {step.output(): step.output().read_bytes() for step in first}
    found = {name for text in texts.values() for name in MARKER.findall(text)}
    headers = sorted(
        name
        for name in (os.fsdecode(raw).replace("\\\\", "\\") for raw in found)
        if not name.startswith("<") and not name.endswith("//")
    )
    state = headers_state(headers)
    meanings = {path: meaning(text) for path, text in texts.items()}
    object_key = digest("object", identity, *meanings.values())
    data = load(object_key)
    if data is not None:
        log("file text-hit", label)
    else:
        # 3. nvcc's steps, those whose input is new
        start = time.monotonic()
        rest = [step for step in steps if not step.preprocesses]

        def front(step: Step) -> None:
            text = next(m for path, m in meanings.items() if str(path) in step.line)
            names = ("--gen_c_file_name", "--stub_file_name", "--gen_device_file_name", "-o")
            outputs = [Path(option(step.words, name) or "") for name in names]
            module = Path(option(step.words, "--module_id_file_name") or "")
            key = digest(tools, step.line, text, module.read_bytes())
            cached(step, key, outputs, label)

        def back(step: Step) -> None:
            ptx = next(word for word in step.words if word.endswith(".ptx"))
            flags = [word for word in step.words if not word.startswith(str(keep))]
            key = digest(tools, "ptxas", *flags, Path(ptx).read_bytes())
            cached(step, key, [step.output()], label)

        def run_all(tool: str, how: Callable[[Step], None]) -> None:
            """For the two cards at once, if there's nothing else to compile"""
            free = (os.cpu_count() or 1) - os.getloadavg()[0]
            with ThreadPoolExecutor(2 if free > 1 else 1) as pool:
                list(pool.map(how, [step for step in rest if step.tool == tool]))

        def plain(step: Step) -> None:
            begin = time.monotonic()
            step.run()
            log("step", step.tool, f"{time.monotonic() - begin:.1f}s", label)

        # cudafe++ first, as cicc reads the name it gives the file
        run_all("cudafe++", plain)
        run_all("cicc", front)
        run_all("ptxas", back)
        for step in rest:
            if step.tool not in ("cudafe++", "cicc", "ptxas"):
                plain(step)
        data = out.read_bytes()
        save(object_key, data)
        seconds = time.monotonic() - start
        save(digest("seconds", label), f"{seconds:.1f}".encode())
        log("file compiled", f"{seconds:.1f}s", label)
    out.write_bytes(data)
    write_depfile(args, source, headers)
    entry = {"headers": headers, "state": state, "object": object_key}
    manifest = [entry, *(old for old in manifest if old["state"] != state)]
    save(manifest_key, json.dumps(manifest[:MANIFEST_ENTRIES]).encode())


def commands(targets: list[str]) -> dict[str, list[str]]:
    """What ninja would run through this script for them, by object"""
    listed = subprocess.run(
        ["ninja", "-t", "commands", *targets],
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    ).stdout
    found = {}
    for line in listed.splitlines():
        if Path(__file__).name in line:
            command = shlex.split(line)
            if "-c" in command and (out := option(command, "-o")):
                found[out] = command
    return found


def seconds_for(out: str) -> float:
    """As long as it took the last time, with whatever options"""
    return float(load(digest("seconds", Path(out).stem)) or 30)


def share(targets: list[str]) -> list[list[str]]:
    todo = []
    for out, command in commands(targets).items():
        _, identity = identify(command[1:])
        manifest = json.loads(load(digest("manifest", identity)) or b"[]")
        if not any(
            headers_state(entry["headers"]) == entry["state"]
            and slot(entry["object"]).exists()
            for entry in manifest
        ):
            todo.append((seconds_for(out), out))
    total = sum(seconds for seconds, _ in todo)
    print(f"{len(todo)} CUDA files to compile, {total:.0f} s", file=sys.stderr)
    if total < ALONE:
        return []
    shares: list[list[str]] = [[] for _ in range(min(MACHINES, int(total / SHARE)))]
    loads = [0.0] * len(shares)
    for seconds, out in sorted(todo, reverse=True):
        least = loads.index(min(loads))
        shares[least].append(out)
        loads[least] += seconds
    return shares


def compile_all(outs: list[str]) -> None:
    """In the order given, the slowest first"""

    def one(command: list[str]) -> None:
        # a file that doesn't compile is reported by the build that needs it
        subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    every = commands(outs)
    for out in outs:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        list(pool.map(one, [every[out] for out in outs]))


def main() -> None:
    command = sys.argv[1:]
    if command[:1] == ["--share"]:
        print(json.dumps(share(command[1:])))
        return
    if command[:1] == ["--compile"]:
        compile_all(command[1:])
        return
    args = command[1:]
    out = option(args, "-o")
    source = next((arg for arg in args if arg.endswith(".cu")), None)
    if "-c" not in args or not out or not source:
        os.execvp(command[0], command)
    # always the same one for a file, as its name gets into nvcc's output, and
    # so locked
    name = digest(os.getcwd(), out)[:16]
    keep = Path(f"/tmp/nvcc-cache-{os.getuid()}") / name
    keep.mkdir(parents=True, exist_ok=True)
    with open(keep.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            build(command, source, Path(out), keep)
        finally:
            shutil.rmtree(keep, ignore_errors=True)


if __name__ == "__main__":
    main()
