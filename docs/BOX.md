# vic box - the container engine

`vic box` runs commands in isolated Linux containers. It is the part of VicLLM
that lets an agent actually *use* a machine: run a shell, build a project, call
`curl`, keep its own filesystem. It ships in the same binary, in C++17, with no
third-party libraries, images, or daemons.

```
$ sudo vic box import base /srv/rootfs        # adopt an existing rootfs
$ sudo vic box run base -- /bin/sh -c 'echo hi inside $(hostname)'
hi inside vic-box
```

Everything below is implemented in `src/box/`. The Studio exposes the same
runtime over HTTP, so an agent does not need a shell to use it.

## What a container is here

| Concern | How it is done |
| --- | --- |
| Isolation | `unshare` of mount, PID, UTS and IPC namespaces (own network namespace when `--net none`) |
| Root | `pivot_root` onto a private mount tree; the host filesystem is not visible |
| Writable layer | tmpfs with a size cap, layered under `overlayfs` where the kernel allows it, plain bind mount otherwise |
| Devices | `/dev/null`, `zero`, `full`, `random`, `urandom`, `tty` bind-mounted from the host (`mknod` is often denied) |
| `/proc`, `/dev/pts` | mounted per container |
| Limits | cgroup v2: `memory.max`, `memory.swap.max`, `cpu.max`, `pids.max` |
| Syscall surface | seccomp filter: no `mount`, `umount2`, `pivot_root`, `reboot`, `swapon`, `kexec`, `ptrace`, `bpf`, ... |
| Identity | container is PID 1, hostname is `vic-box` (or `--hostname`), uid 0 is mapped to the invoking user's kernel credentials |
| Cleanup | the whole cgroup is killed when the container stops, orphans included |

A container that writes to `/` writes to the tmpfs layer and disappears with
it. `--keep` keeps the record; the layer is never written back into the image
unless a *build* step asks for it (`writable_root`, used by `RUN`).

## Images

An image is a directory plus a JSON manifest. There is no tar, no registry and
no layer cache: `COPY`/`RUN` are applied to a private workspace and the result
is copied into the store under `~/.vic/box/images/<name>/` (override with
`VIC_BOX_HOME`).

```bash
sudo vic box build ./ctx -t mybox          # reads ./ctx/CONTAINERFILE
sudo vic box images                        # name, digest, size, files
sudo vic box rmi mybox                     # remove the image
sudo vic box ps                            # container records (--keep)
```

`CONTAINERFILE` supports:

```
FROM base | scratch        # an image name, a path to a rootfs dir, or scratch
COPY src [src...] /dst     # files or directories, modes preserved
RUN command                # /bin/sh -c command, committed to the image
ENV KEY=value [KEY=value]  # merged into the image environment
WORKDIR /path
CMD ["/bin/sh"]            # JSON array or plain words
```

Run images can be imported from anything you already have (a chroot, a rootfs
tarball you extracted, `/` minus the kernel):

```bash
sudo vic box import debian /srv/debian-rootfs
```

The digest is `sha256:` over a sorted manifest of every path, mode, size and
content hash, so two builds of the same tree get the same id.

## Running

```bash
sudo vic box run IMAGE [options] [--] [command...]
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--memory-mb N` | 512 | hard `memory.max` (which also caps `memory.swap.max`) |
| `--cpus X` | 1 | `cpu.max` as `X * 100000 / 100000` |
| `--pids N` | 256 | `pids.max`, forks beyond it fail with `EAGAIN` |
| `--rw-mb N` | 256 | size of the writable tmpfs layer |
| `--fs-mb N` | 4096 | size of the container's own `/tmp` |
| `--workdir DIR` | image `WORKDIR` | different `cwd` inside |
| `--env K=V` | - | repeatable, overrides the image environment |
| `--hostname NAME` | `vic-box` | UTS name |
| `--net none` | host netns | own loopback-only network namespace |
| `--no-seccomp` | seccomp on | drop the syscall filter |
| `--timeout S` | none | kill after S seconds, exit code 124 |
| `--keep` | record removed | leave the container record for `vic box ps` |

Exit codes: the container's own code, `124` on timeout, `125` on a runtime
failure (with a one-line reason), `126` if the program is not executable, `127`
if it is not found. `--` ends vic's options so `-c`, `-n` and friends reach
the container.

Streaming: `vic box run` inherits stdin/stdout/stderr, so `| head`, `< file` and
Ctrl-C behave like any other command. Redirect when you drive it from a
terminal-manager that waits on the pty.

## The agent API

`sudo vic ui` also serves the sandbox, which is how an agent uses it without a
shell:

```
GET  /api/tools                 what the sandbox offers (self-describing)
GET  /api/box/images            images with digest, size, file count, cmd
GET  /api/box/containers        container records (--keep)
POST /api/box/run               {"image","cmd","env","memory_mb","cpus",
                                 "pids","network","timeout_s"}
                                -> SSE: {"type":"output","text":...}
                                        {"type":"exit","code":N,"id":...}
                                        {"type":"error","error":...}
POST /api/tools/fetch           {"url"} -> {"title","text"} (HTML to text)
```

`cmd` is either a string (run through `/bin/sh -c`) or an argv array. Runs are
serialised: one container at a time, so a chat cannot fork-bomb the machine
through five tabs.

`web_fetch` is the reading side of a browser: it fetches `http://` and
`https://` through the system `curl` (TLS, redirects, 2 MiB cap, 20 s), strips
scripts, styles and tags and returns at most 20k characters of text plus the
`<title>`. Combined with `box_run` plus `curl`/`git` inside an image, an agent
can drive the web the way a person would.

## Browsing from inside a container

Images with a network client and host networking can reach the internet:

```bash
sudo vic box build ./ctx -t netbox   # FROM base + COPY curl and its libraries
sudo vic box run --net none netbox -- /usr/bin/curl -sS https://example.com
```

`--net none` gives loopback only; the default shares the host network
namespace. A full browser is a matter of putting one in the image
(`COPY chromium /usr/bin/` plus its libraries, or `import` a rootfs that has
one) and running it headless against `127.0.0.1`.

## Requirements and limits

* Linux with namespaces, cgroup v2 and `CAP_SYS_ADMIN` (root, or a user
  namespace with `--no-seccomp`). The test suite skips container runs when it
  is not root.
* `sudo` is not required when the binary already runs as root (`sudo vic ui`).
* Nested overlayfs is often unavailable (Docker inside Docker), so the writable
  layer falls back to a plain bind mount of a per-container copy; the cap is
  then advisory. `vic box` prints nothing when the fallback happens - check
  `docs/BOX.md` if you need the overlay path.
* `mknod` is usually denied, so `/dev` is bind-mounted rather than created.
* One kernel: `uname -a` inside the container reports the host kernel.
* No image registry, no layer cache, no restart policies. `vic box` is a
  sandbox for agents, not a replacement for Docker's ecosystem.

## Tests

```bash
make test                 # logic: parser, store, digests, build without RUN
sudo ./build/tests box    # the real engine: namespaces, limits, seccomp, API
```

The container tests use `tests/box_probe.c`, a statically linked probe compiled
by `make` (skipped if the toolchain has no static libc). They check PID 1,
hostname, root isolation, writable layer, seccomp denial, network namespaces,
exit codes, timeout, memory OOM, `pids.max`, orphan cleanup, `RUN` persistence
and the build digests.
