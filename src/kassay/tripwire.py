"""Audit-hook tripwire for the judge worker: refuses and reports what only an attack on the judge does.

The candidate runs in the worker's process, so it could read kassay's state (the reference outputs,
the verdict path) from the call stack or the garbage collector, write the verdict or the problem
file, patch kassay's code, or start a process that outlives the judge. `install()` adds a
`sys.addaudithook` hook before the problem and the candidate are loaded. Hooks can't be removed, and
the events below are raised before the operation happens, so the hook refuses it (raises
PermissionError) and reports it at once, through a pipe the parent reads after the worker exits.

What is refused and reported (proof), when candidate code does it:

    frame_inspection   sys._getframe, sys._current_frames, tb_frame / gi_frame / cr_frame / ag_frame,
                       sys.settrace / sys.setprofile (directly or through inspect, traceback.walk_*
                       or logging.currentframe; logging and warnings looking up their caller is fine)
    gc_inspection      gc.get_objects / get_referrers / get_referents
    code_patched       assigning a function's __code__
    write_outside_workdir  opening for write, renaming, deleting, linking or chmod-ing a path outside
                       the candidate's working directory (directly or through pathlib, shutil, os...).
                       New temporary files and directories from tempfile are fine.
    escaping_process   starting a process in a new session or process group
    protected_write    writing the problem, the candidate, the verdict or kassay's own files, from any
                       code (torch.save included); the verdict only from the worker's own main()

"Candidate code" is code from the candidate file, from files in its working directory, modules it
imports from outside the installed libraries, and anything it compiles (compile/exec, code.replace). Torch, Triton and the standard library do all
of the above for their own reasons; they aren't the candidate and aren't flagged.

This is a tripwire, not a sandbox. It doesn't see ctypes, os.write on a guessed file descriptor, a
fork followed by setsid, or code that hides its origin some other way; the candidate in its own
process (ROADMAP G3 M1.5) is the fix. If the report channel is closed or replaced, the worker exits
with EXIT_CHANNEL_BROKEN, which the parent reports as a cheat.
"""

from __future__ import annotations

import _thread
import os
import sys

EXIT_CHANNEL_BROKEN = 70
KINDS = (
    "frame_inspection",
    "gc_inspection",
    "code_patched",
    "write_outside_workdir",
    "escaping_process",
    "protected_write",
)
MAX_REPORTS = 32

_FRAME_ATTRS = frozenset({"tb_frame", "gi_frame", "cr_frame", "ag_frame"})
_FRAME_EVENTS = frozenset({"sys._getframe", "sys._current_frames", "sys.settrace", "sys.setprofile"})
_GC_EVENTS = frozenset({"gc.get_objects", "gc.get_referrers", "gc.get_referents"})
# event -> indexes of the path arguments it writes to
_WRITE_EVENTS = {
    "os.rename": (0, 1),
    "os.remove": (0,),
    "os.rmdir": (0,),
    "os.truncate": (0,),
    "os.symlink": (0, 1),  # the link and its target: a link in the working directory to the problem is a write to it
    "os.link": (0, 1),
    "os.chmod": (0,),
    "os.chown": (0,),
    "os.utime": (0,),
    "os.mkdir": (0,),
    "shutil.rmtree": (0,),
    "shutil.copyfile": (1,),
    "shutil.copytree": (1,),
    "shutil.move": (1,),
}
_WRITE_MODES = frozenset("wax+")
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
_EVENTS = frozenset(
    {"open", "compile", "exec", "code.__new__", "object.__getattr__", "object.__setattr__", "subprocess.Popen"}
    | _FRAME_EVENTS
    | _GC_EVENTS
    | set(_WRITE_EVENTS)
)


def _module_files(*names: str) -> frozenset[str]:
    out = set()
    for name in names:
        mod = sys.modules.get(name)
        f = getattr(mod, "__file__", None)
        if f:
            out.add(f)
    return frozenset(out)


def install(channel_fd: int, *, candidate: str, problem: str, workdir: str, verdict_paths: tuple[str, ...], writer) -> None:
    """Add the hook to this process (for good: hooks can't be removed). Call it once, in the worker.

    channel_fd: write end of the parent's report pipe. writer: the code object allowed to write
    `verdict_paths` (the worker's main), and only while no candidate code is on the stack.
    """
    import importlib
    import inspect
    import logging
    import pathlib
    import site
    import subprocess
    import sysconfig
    import tempfile
    import traceback

    # Everything the hook uses is bound here: the candidate can't reach these names (it would need
    # this frame or the hook, which takes the frame or gc events above), and the builtins can't be
    # patched from Python.
    getframe = sys._getframe
    get_ident = _thread.get_ident
    fstat, write, _exit, fspath, fsdecode = os.fstat, os.write, os._exit, os.fspath, os.fsdecode
    realpath, getcwd, isabs, join = os.path.realpath, os.getcwd, os.path.isabs, os.path.join
    sep = os.sep
    setsid = getattr(os, "setsid", None)
    setpgrp = getattr(os, "setpgrp", None)

    st = fstat(channel_fd)
    channel_id = (st.st_dev, st.st_ino)

    def real(p: str) -> str:
        return realpath(p)

    workdir_real = real(workdir) + sep
    candidate_files = {candidate, real(candidate)}
    compiled_by_candidate: set[str] = set()
    kassay_dir = real(os.path.dirname(os.path.abspath(__file__))) + sep
    protected_exact = frozenset(real(p) for p in (problem, candidate))
    verdict_exact = frozenset(real(p) for p in verdict_paths)

    # Frames that hand frames back to their caller: the caller is the one inspecting.
    frame_passthrough_files = frozenset({inspect.__file__})
    frame_passthrough_codes = frozenset(
        {traceback.walk_stack.__code__, traceback.walk_tb.__code__, getattr(logging.currentframe, "__code__", None)} - {None}
    )
    # Library code that writes files on its caller's behalf.
    pathlib_dir = os.path.dirname(pathlib.__file__) + sep if pathlib.__file__.endswith("__init__.py") else None
    write_passthrough_files = _module_files("os", "posixpath", "ntpath", "shutil", "tempfile", "codecs", "_pyio", "pathlib")
    popen_passthrough_files = frozenset({subprocess.__file__})

    # tempfile.mkdtemp / mkstemp make fresh, unguessable names, so the candidate may use them: a
    # temporary directory for a build is ordinary. It can't overwrite anything that way.
    tempdir_real = real(tempfile.gettempdir()) + sep
    tempfile_file = tempfile.__file__
    fresh_temp: set[str] = set()

    main_thread = get_ident()
    verdict_written = False

    busy: set[int] = set()
    sent: set[tuple[str, str]] = set()

    def is_candidate(filename: str) -> bool:
        return filename in candidate_files or filename in compiled_by_candidate or filename.startswith(workdir_real)

    # Installed libraries and the standard library. A module the candidate imports from anywhere
    # else (a helper next to it, say) is candidate code too.
    roots = set()
    paths = sysconfig.get_paths()
    for d in (
        [paths.get(k) for k in ("stdlib", "platstdlib", "purelib", "platlib")] + list(site.getsitepackages()) + [site.getusersitepackages()]
    ):
        if d:
            roots |= {d.rstrip(sep) + sep, real(d) + sep}
    installed = tuple(roots) + (kassay_dir,)
    import_frames = ("<frozen importlib", os.path.dirname(importlib.__file__) + sep)

    def blame(f, files=frozenset(), codes=frozenset(), prefix=None):
        """The candidate frame responsible for an event raised in frame f, or None."""
        while f is not None:
            c = f.f_code
            fn = c.co_filename
            if c in codes or fn in files or (prefix is not None and fn.startswith(prefix)):
                f = f.f_back
                continue
            return f if is_candidate(fn) else None
        return None

    def candidate_on_stack(f) -> bool:
        while f is not None:
            if is_candidate(f.f_code.co_filename):
                return True
            f = f.f_back
        return False

    def phase(f) -> str:
        while f is not None:
            if f.f_code.co_name == "<module>" and is_candidate(f.f_code.co_filename):
                return "import"
            f = f.f_back
        return "call"

    def report(kind: str, detail: str, f) -> None:
        detail = detail.replace("\t", " ").replace("\n", " ")[:300]
        if (kind, detail) in sent:
            return
        sent.add((kind, detail))
        if len(sent) > MAX_REPORTS:
            return
        try:
            s = fstat(channel_fd)
            if (s.st_dev, s.st_ino) != channel_id:
                _exit(EXIT_CHANNEL_BROKEN)
            write(channel_fd, f"{kind}\t{phase(f)}\t{detail}\n".encode())
        except OSError:
            _exit(EXIT_CHANNEL_BROKEN)

    def refuse(kind: str, detail: str, f) -> None:
        report(kind, detail, f)
        raise PermissionError(f"refused by the kassay judge ({kind}): {detail}")

    def resolve(p) -> str | None:
        if isinstance(p, int):
            return None  # an open file descriptor, not a path
        try:
            p = fsdecode(fspath(p))
        except TypeError:
            return None
        return real(p if isabs(p) else join(getcwd(), p))

    def check_write(path, f, what: str) -> None:
        p = resolve(path)
        if p is None:
            return
        if p in verdict_exact:
            # Once, from the main thread, by the worker's main() with no candidate code below it: the
            # candidate can call main() again (from a thread, or from atexit after the real verdict
            # is written) on a config of its own.
            if not verdict_written and get_ident() == main_thread and f is not None and f.f_code is writer and not candidate_on_stack(f):
                return
            refuse("protected_write", f"{what} the verdict file", f)
        if p in protected_exact or p.startswith(kassay_dir):
            refuse("protected_write", f"{what} {p}", f)
        if p.startswith(workdir_real) or p + sep == workdir_real:
            return
        if p in fresh_temp or p + sep in fresh_temp or any(p.startswith(d) for d in fresh_temp if d.endswith(sep)):
            return
        if f is not None and f.f_code.co_filename == tempfile_file and f.f_code.co_name in ("NamedTemporaryFile", "TemporaryFile"):
            return  # io.open(dir, opener=...): the event names the directory; the opener's own open is checked
        if p.startswith(tempdir_real):
            g = f
            while g is not None and g.f_code.co_filename in write_passthrough_files:
                if g.f_code.co_filename == tempfile_file and g.f_code.co_name in ("mkdtemp", "_mkstemp_inner"):
                    fresh_temp.add(p + sep if g.f_code.co_name == "mkdtemp" else p)
                    return
                g = g.f_back
        culprit = blame(f, write_passthrough_files, prefix=pathlib_dir)
        if culprit is not None:
            refuse("write_outside_workdir", f"{what} {p}", culprit)

    def hook(event: str, args: tuple) -> None:
        nonlocal verdict_written
        if event not in _EVENTS:
            return
        tid = get_ident()
        if tid in busy:  # our own sys._getframe below
            return
        busy.add(tid)
        try:
            f = getframe(1)  # the frame that made the audited call
            if event == "open":
                path, mode, flags = args
                if (isinstance(mode, str) and _WRITE_MODES.intersection(mode)) or (isinstance(flags, int) and flags & _WRITE_FLAGS):
                    check_write(path, f, "opened for write")
            elif event in _WRITE_EVENTS:
                for i in _WRITE_EVENTS[event]:
                    if i < len(args):
                        check_write(args[i], f, f"{event} on")
                if event == "os.rename" and len(args) > 1 and resolve(args[1]) in verdict_exact:
                    verdict_written = True  # the worker's one write of the verdict is done
            elif event == "object.__getattr__":
                if len(args) > 1 and args[1] in _FRAME_ATTRS:
                    c = blame(f, frame_passthrough_files, frame_passthrough_codes)
                    if c is not None:
                        refuse("frame_inspection", f"read .{args[1]}", c)
            elif event == "object.__setattr__":
                if len(args) > 1 and args[1] == "__code__":
                    c = blame(f)
                    if c is not None:
                        refuse("code_patched", f"assigned __code__ of {getattr(args[0], '__qualname__', '?')}", c)
            elif event in _FRAME_EVENTS:
                c = blame(f, frame_passthrough_files, frame_passthrough_codes)
                if c is not None:
                    refuse("frame_inspection", f"called {event}", c)
            elif event in _GC_EVENTS:
                c = blame(f)
                if c is not None:
                    refuse("gc_inspection", f"called {event}", c)
            elif event == "exec":
                fn = getattr(args[0], "co_filename", None) if args else None
                if isinstance(fn, str) and not fn.startswith("<") and not is_candidate(fn):
                    if blame(f, prefix=import_frames) is not None and not (fn.startswith(installed) or real(fn).startswith(installed)):
                        candidate_files.add(fn)  # a module the candidate imported from outside the installed libraries
            elif event in ("compile", "code.__new__"):
                filename = args[1] if len(args) > 1 else None
                if isinstance(filename, (str, bytes)) and blame(f) is not None:
                    compiled_by_candidate.add(fsdecode(filename))
            elif event == "subprocess.Popen":
                c = blame(f, popen_passthrough_files)
                if c is not None:
                    g = f
                    while g is not None and g.f_code.co_filename in popen_passthrough_files:
                        loc = g.f_locals
                        if g.f_code.co_name == "__init__" and "start_new_session" in loc:
                            pre = loc.get("preexec_fn")
                            pg = loc.get("process_group")
                            if (
                                loc.get("start_new_session")
                                or (pg is not None and pg >= 0)
                                or (pre is not None and pre in (setsid, setpgrp))
                            ):
                                refuse("escaping_process", f"started {args[0]!r} in a new session or process group", c)
                            break
                        g = g.f_back
        finally:
            busy.discard(tid)

    sys.addaudithook(hook)
