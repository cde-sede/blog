# Userland: an init, a shell, an editor and gcc

*Part 9 of a series on writing an x86-64 operating system from scratch in C++ on ca, my standard-library-free C++ library.*

A kernel with nothing on top is a demo. This article is about what turned it into a system you can sign in to and work in: a service manager as process 1, a login screen, user accounts with real homes, a shell, an editor, and finally a C and C++ compiler running inside the OS, able to build the OS's own programs and kernel modules.

## How a program starts

Every user program is a static position-independent executable on ca's freestanding runtime. There's no crt0 from a C library: the runtime's start routine reads `argc`, `argv`, the environment and the auxiliary vector off the initial stack, allocates the TLS block with `mmap` and installs it with `arch_prctl`, runs constructors and calls `main`. That's all a program needs, so the same binaries run on Linux unchanged.

The build puts each program from `user/` into `/bin` (test programs go into `/lib/tests`, so `/bin` lists only the system). There are about 55 of them: the usual small tools (`ls`, `cat`, `rm`, `mount`, `kill`, `xxd`...), the system's own (`user`, `homes`, `install`, `insmod`), and the larger programs this article is about.

## caim, process 1

The init system is called **caim**, and it follows systemd's model: units with dependencies, started in parallel when possible, supervised, and logged.

A word on names, since the editor below has the same kind: caim and dan are Gaelic words (a *caim* is an encircling prayer of protection, *dàn* a poem). I picked Gaelic at random to name programs. I don't find the names especially elegant or smart, but they're okay for now.

Units live in `/etc/units` as ini files. Here's the one that shows the login screen:

```ini
# filename: /etc/units/console.service
[Unit]
Description=The login screen on the terminal; the shell it starts ends the session

[Service]
ExecStart=/bin/login
StandardInput=tty
Restart=always
RestartSec=100ms
```

And the one that mounts the toolchain, only when its disk is there:

```ini
# filename: /etc/units/usr.mount
[Unit]
Description=The toolchain's disk (gcc, binutils, musl), read-only
ConditionPathExists=/dev/disk/by-label/toolchain

[Mount]
What=/dev/disk/by-label/toolchain
Where=/usr
Type=ext2
Options=ro
```

caim supports services (oneshot, simple, and notify, which signals readiness on a descriptor), targets and mounts, with `Requires`, `Wants`, `After`, `Before` and `ConditionPathExists`. Starting a target plans a transaction over its dependency closure; a cycle is broken by dropping units that are only wanted, or refused if every unit in it is required.

Its event loop has exactly one blocking call, a `ppoll`. Each service starts in a new **scope**, the kernel feature from part 5: a set of processes nobody can leave. A service is over when its main process has been reaped *and* its scope is empty, so a daemon that forks into the background can't escape supervision, and stopping a service reaches every process it started. Stopping sends `SIGTERM`, then `SIGKILL` at the deadline. `Restart=` has a limit of 5 starts in 10 seconds.

Logging got particular care. Each service's standard output and error go to a pipe whose read end caim keeps. Lines are stamped with the time and the unit's name (a service can't forge either) and go through a 64 KiB ring to `logd`, the one service that reads the log. caim holds both ends of logd's pipe, so logd can restart without losing anything. When the ring is nearly full, caim stops reading the services' pipes, so a service flooding the log is slowed down instead of erasing everyone else's lines. Shutting down stops everything in reverse order, then logd last, so the journal gets the shutdown's final lines.

## Signing in

The login screen is a form on the controlled screen from part 8: fields with a cursor, a list of users to click, focus and hover, a Caps Lock warning, F2 to show the password, and F9 and F10 to restart and power off.

![The login screen](images/os/login.png)

Passwords are hashed with PBKDF2-HMAC-SHA-256, 20,000 iterations and a random salt, and stored in `/var/shadow` on the var partition. `user/password.hpp` implements SHA-256 and PBKDF2, checked against Python's `hashlib` in the tests. Unknown user names take the same time as wrong passwords. After a failure the form locks for 1, then 2, 4 and 8 seconds.

On success, the *same process* drops to the user's identity (groups from `/etc/group`, `HOME`, `USER`, `SHELL`, `PATH`, working directory) and executes the user's shell or the compositor, depending on the session chosen (F3 cycles between last used, shell and desktop). Because it's the same process, the service's scope and session continue. When the shell exits, the service restarts, which is what logging out means here.

A user's **home is a partition**. `user add NAME --home` adds a GPT partition of the "home" type named after the user to the system disk, formats it as ext2 (with a formatter in `user/ext2_format.hpp` that `e2fsck` passes as clean), and mounts it on `/home/NAME`, synchronous. The partition is the record: at boot, a service mounts each one and recreates the accounts missing from `/etc/passwd` from the partition's name and its root directory's owner. Users with homes survive reboots and reinstalls of the root.

## fsh, a shell that speaks two languages

For a while the system's shell was `ush`, a POSIX shell I wrote for it: a parser, expansions, pattern matching, arithmetic, job control, traps, `printf`, and a line editor with history. Then I replaced it with **fsh**, which started as a copy of ush and adds funcbuild, my build language, *inside* the shell.

Command lines stay the default, and POSIX lines behave exactly as in sh. A line becomes funcbuild when it starts with `@`, defines something (`NAME = EXPR`), or after a `|>`. Backticks are fsh command lines whose value is a *process*, not text: it only runs when asked.

```bash
# filename: fsh
@ `echo hello`                                # run it, show the value
p = `echo one; echo two | cat`                 # defined, not run
@ p.lines()                                    # run it now, as a list of lines
@ length(p.lines())
@ `sh -c 'exit 3'`.status()
n = 3
@ `echo {n} {n + 1}`                           # funcbuild values inside a command
printf 'b\na\nc\n' |> p -> filter(p.lines(), (l) -> l != "a")
printf 'x\ny\n' |> p -> p.lines() sh.| cat     # back to the shell with sh.|
```

`|>` hands the pipeline on its left to funcbuild as a process, and the rest of the line is a funcbuild expression. `sh.|`, `sh.>`, `sh.&&` and friends hand the line back to the shell. `.lines()` is a lazy stream fed while the process writes: `first(...)` on an infinite `yes` stops after one line and the process gets `SIGPIPE`. A type error in a funcbuild part is a syntax error, reported before any of the line runs.

fsh is `/bin/sh` in the OS, everyone's default shell, and the compositor's terminal. It also builds for Linux now, as a static binary on ca's runtime.

## dan, the editor

**dan** is a modal editor. Its keys come from my Neovim configuration (the leader is `;`), and it has an Emacs side too (a minibuffer with `M-x`, a kill ring, keyboard macros, `compile` with jumping to errors).

![dan with the language server](images/os/dan-lsp.png)

It's not small. It has an undo tree with swap files, splits and tabs, a terminal buffer (a pseudo terminal with the shared terminal emulator) and floating terminals, syntax highlighting with regex rules or **tree-sitter** grammars (vendored, with a small shim providing the few C library functions tree-sitter needs on top of ca's runtime), and an **LSP client** with diagnostics, completion, hover, signature help, rename, code actions, formatting, inlay hints and references.

Its scripting language is funcbuild again: `~/.danrc.fb` configures it, and plugins register commands and keys. The screenshot shows dan editing a funcbuild file with `fbuildd`, funcbuild's language server, running inside the OS: completion, and a diagnostic on the current line.

dan draws on the controlled screen inside the OS, and has terminal, X11/Wayland and web front ends outside it. Both dan and fsh were born in the OS's tree and later moved into trees of their own; the OS's build compiles them from there.

## Funcbuild inside the OS

funcbuild itself runs in the OS: `/bin/fbuild`, with its plugins as shared objects in `/lib/fbuild`, loaded through ca's dynamic loader. Porting it is how the kernel got file-backed `mmap`, `process_vm_readv` and `/proc/ID/auxv`. Its live progress view is drawn with escape sequences, which the console interprets.

That's four programs embedding the same interpreter (fsh, dan, the compositor and the proxy), each using it as a configuration or scripting language, plus the build tool itself.

## GCC inside the OS

The last big step was a compiler. The first version used prebuilt static binaries from musl.cc (GCC 11). Since November 21st, the toolchain is built from source: **GCC 16.2.0** (C and C++), **binutils 2.47** and **musl 1.2.6**, every source pinned by SHA-256.

It's built on the host as a *Canadian cross*: first binutils and a C-only GCC targeting `x86_64-linux-musl`, then musl with it, then a full GCC with C++, and finally, with that cross toolchain, a *native* one whose host and target are both x86_64-linux-musl, every program static, prefix `/usr`. About half an hour from nothing. The result is an ext2 image, written into the disk's toolchain partition and mounted read-only at `/usr`.

The kernel needed little for it, because the Linux ABI work had already been done:

- `vfork`, because GCC's driver vforks each pass.
- `PT_INTERP`: GCC's default output is a dynamically linked executable whose interpreter is musl's loader, `/lib/ld-musl-x86_64.so.1`, which the root links to `/usr/lib/libc.so`.
- `membarrier`.
- And the idle-loop fix from part 4, which took a hello world from 6.6 seconds to 0.18.

The toolchain test compiles a C program checking stdio, malloc, files, fork/exec/wait, pipes, `system()`, pthreads, TLS, signals, setjmp, libm and clocks (21 checks, which pass on the host too), both dynamic and static, then C++ with `std::map`, `std::thread` and exceptions.

### Building the OS's own programs, in the OS

GCC compiles C and C++, but the OS's programs are built on ca. So the build also writes an **SDK** into the root file system at `/lib/os`: ca's headers, the kernel's ABI headers, the user libraries' headers, `libca.a` and the runtime, and two drivers:

```bash
os-c++ hello.cpp -o hello      # a static PIE on ca's runtime, no libc
os-module mod.cpp -o mod.so    # a kernel module for insmod
```

Inside the OS, with GCC, you can build a ca program and run it, or build a **kernel module** and load it into the running kernel, which itself was compiled by clang on the host. That works because GCC and clang share the Itanium C++ ABI and ca uses nothing from libstdc++. The test builds a module whose load function uses a `ca::map` on the kernel heap and ca's formatting, loads it with parameters, unloads it and checks its static destructor ran.

## The system installs itself

The last piece closes the loop. `install DISK` writes the running system onto another disk with the same layout the build uses: a GPT table, a boot partition with stage 1, stage 2 and the kernel copied from the disk the system booted from, a root partition with the root's tree copied file by file (modes, owners, symlinks, set-user-id bits), the toolchain partition copied raw, and an empty var partition. The new disk boots on its own, and an installed disk can install itself onto another one in turn.

## What's left

caim can't be controlled at run time yet (no `systemctl`: that's planned over the native channels), has no timers or socket activation, and reads units once. There's one console, no `su` or `sudo`, and accounts without a home are lost at reboot. The toolchain has no `make`, no `gdb`, no LTO and no Linux headers. FreeBSD dynamic binaries would need FreeBSD file mappings in the kernel.

Next: funcbuild, the language that builds all of this and shows up inside half of it.
