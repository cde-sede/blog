# What the kernel taught the library

*Part 11 of a series on writing an x86-64 operating system from scratch in C++ on ca, my standard-library-free C++ library.*

This whole project started as a test. ca makes claims (no hidden allocation, no hidden failure, nothing from libc), and a kernel is the one environment where none of those claims can lean on anything. Nine articles later, here's the verdict: what held up, what didn't, and how I tested a system this size without losing my mind.

## What held up

**`ca::result` everywhere.** The kernel has no exceptions and no `errno`. Every fallible function returns a `ca::result`, and the error travels up with `.propagate()` until a system call hands it back to user space as `-errno`. ca's error codes are Linux's errno numbers, so a failure deep in ext2 ("no space left") reaches the program with no translation table in between. When I read a kernel function, its failure modes are in its signature.

**The allocator interface.** Making ca's containers work in ring 0 took two small stateless classes: one over the buddy allocator, one over the heap. From then on the kernel used the same `map`, `hashmap`, `dynamic_array` and strings as user programs, and I almost never wrote a data structure by hand. It's the strongest evidence that ca's "every container names its allocator" rule is worth its verbosity.

**The writer interface.** `ca::format_to(writer, "{}", ...)` works on anything with a `write` method. The kernel console is a writer that fans out to the serial port and the framebuffer, `/proc` files are written by formatting into a buffer, and kernel types print themselves with a `display` method. Formatting in the kernel looks the same as in a user program.

**Checked access.** Dereferencing an unchecked `optional` or `result` is a compile-time error, and an access that's still wrong at run time traps. It's strict in day-to-day use, and it catches real bugs. It also led to three rules (check every result before `*`, emplacing unchecks an optional, two calls are two optionals) that I now follow in ca code everywhere.

**Header-only layers.** Most of ca is templates and inline functions. The kernel uses layers 1, 2, 4 and 5 freely, and from layer 3 (the Linux system call wrappers) it only takes constants and types, such as `ca::sys::terminal_settings`, which is Linux's `termios` layout, used by the kernel's terminals as is. With `--gc-sections`, the Linux-only code simply disappears from the kernel.

**Same binaries on both sides.** Because ca programs are static Linux executables, most of the OS's test programs run on Linux too. Linux became the oracle: a test passes on the host first, then it has to pass in the OS.

## What didn't: the gap list

Every time the kernel or a program needed something ca didn't have, it was recorded as a gap instead of being quietly worked around. There are around thirty so far, in a few groups.

**Missing error codes.** `ca::errc` didn't have `EROFS`, `E2BIG`, `EMLINK`, `ENODEV`, `ENOTBLK`, `EFBIG`, or most of the socket ones (`ENOTSOCK`, `EMSGSIZE`, `ENOPROTOOPT`, `EHOSTUNREACH`...). The kernel defines them locally as `ca::error{30}` and friends. Small, but a sign that ca's error set was built from what a *user program* typically sees, not what a kernel has to produce.

**Missing wrappers.** No `FIONREAD`/`FIONBIO`, no `rt_sigpending`, `getsid`, `pause`, `sigsuspend`, `sigaltstack`, `sigqueue`, no `SA_SIGINFO`/`SA_RESTART`/`SA_ONSTACK`, no stopped or continued states in `waitpid`, no `TIOCSCTTY`, no `eventfd`, `timerfd`, `memfd_create`, `MAP_SHARED` or `AF_UNIX` control messages, no module calls. The test programs use ca's raw `syscall::invoke` with their own structures. Writing a POSIX shell and a test suite for signals is a very efficient way to find every missing corner of a system call wrapper library.

**Missing utilities.** A few small, general pieces were missing: little-endian and big-endian loads from byte spans (ext2, GPT and the TrueType reader each have their own), and ASCII case-insensitive comparison (the proxy has one). Those belong in a general library. Most of the code the system needed doesn't: a file system, a partition table's checksum or password hashing are the system's own business, not ca's.

**Design issues.** These are the interesting ones:

- **Short strings live inside the object.** `ca::str` stores up to 23 characters inline, so a view of a local string dies with it. The shell kept texts alive in an arena to work around it.
- **`ca::array` can't be initialized with more than about 256 elements**: its constructor folds over them past clang's nesting limit. The AML test table is a plain array.
- **ca's dynamic loader can't serve the kernel.** Its relocation core (relative relocations, RELR, symbol lookup order, init and fini arrays) is tied to its file descriptor and `mmap` layer, so the kernel module loader has its own copy built on ca's ELF views. Splitting the core from the mapping would let both share it.
- **Trap reasons are dropped.** `ca::trap("reason")` with no handler installed just runs `ud2`, so a kernel trap shows up as "invalid opcode" and `addr2line` has to name the check. A hook to report the reason would make every trap self-explanatory.
- **No run-time printf.** ca's `printf` parses its format at compile time, so the shell's `printf` builtin renders by hand.

**FreeBSD's calls and constants.** ca's system call generator only has a Linux backend, so the FreeBSD namespace's numbers, structure layouts and constants were written by hand. That wasn't a flaw in ca's design. ca was designed from the start to be as platform-independent as possible and to always provide an alternative, and FreeBSD support in ca was always planned. It was a matter of motivation. As I wrote code, especially in ca's system layer, I was progressing on features faster and faster, and had less and less downtime: the time I'd otherwise spend revisiting code already in the library for marginal improvements. A second backend for the generator is exactly that kind of work.

Some of these have already been answered in ca since they were found (the heap was split into an engine with a pluggable page source, which is what the kernel heap now uses). The rest is a to-do list for the library, written by its most demanding user.

## How it was tested

A system this size can't be tested by booting it and looking. Most of the testing is whole-system, through a few layers of tools.

**Boot checks.** Built with `fbuild -t`, the kernel runs checks at boot: the frame allocator, the heap, a breakpoint through the IDT, threads and preemption, every disk (bulk reads against one-by-one reads, concurrent readers, write and read back on non-boot disks), the AML interpreter on a compiled test table, the block cache on an in-memory counting disk, and ChaCha20 against RFC 8439's test vector. Without `-t`, the checks aren't called and the linker drops them.

**Scripted boots.** `qtui` boots QEMU with `-snapshot`, types commands through QMP, splits the serial output into one entry per command, and runs `.qt` scripts like this one, from the proxy's test:

```
# filename: tools/tests/proxy.qt
@timeout 30
run ush
@expect ush: a ca shell
proxy --check
@expect localhost on 0\.0\.0\.0:8888: files of /srv/hello
proxy > /tmp/proxy.log &
@wait 2
@host python3 tools/netpeer.py http {proxy} /
@expect HTTP/1\.1 200 OK
@expect <h1>Hello, world</h1>
@host python3 tools/netpeer.py http {proxy} /../etc/passwd localhost 400
@expect status 400
```

Lines starting with `@` are the driver's: wait for a regex on the serial log, run a command on the host, click with the tablet, press keys one at a time, take a screenshot. Everything else is typed into the guest. There are scripts for the shell, signals, file systems, ext2, sockets, the network, ptys, the screen, fonts, the compositor, the editor, the init system, logins, homes, kernel modules, FreeBSD and the toolchain.

**Host-side oracles.** Where an external tool knows the right answer, the tests ask it: `e2fsck -fn` and `debugfs` for ext2 images the OS wrote, `sgdisk -v` for partition tables, Python's `hashlib` for password hashes, HarfBuzz for font shaping (44,604 strings per font, 0 differences), FreeBSD's own `/rescue` for the FreeBSD ABI, and Linux itself for every test program that runs on both.

**Leak checks.** The kernel shell's `mem` prints the exact number of free frames. Tests run the same thing several times with `mem` in between, and the count must not move. Loading and unloading kernel modules four times over, or running the compositor's native-client test three times in a row, must leave memory exactly where it was.

**Mutation testing.** A test only counts once I've seen it fail, and its expected values have to come from somewhere other than the code under test (I used AI heavily to check both; part 12 has more). For most features, I broke the code on purpose (removed a check, ignored a hold, left `RELRO` writable, treated shared pages as copy-on-write) and confirmed the test caught it. The users-and-groups test went through this for 36 separate checks, one at a time. Kernel protections went one step further: scratch kernels with injected misbehavior (stack overflows, executing user pages, reading user memory from the kernel) booted to prove that guard pages, NX, SMEP and SMAP actually fire.

**Release builds too.** Every change is built and booted in release mode as well as debug before it's called done. `-Werror` and the optimizer find things debug builds don't, like a lambda capture only used in a debug-only path.

## The biggest gaps

The list of what's missing has been at the end of every article. The big items:

- **SMP.** Per-CPU run queues and heaps, TLB shootdowns, and per-CPU descriptor tables. The largest piece of work, and the one the code was structured to allow.
- **A native file system** alongside ext2, which is the next storage step. ext2 has no journal.
- **UEFI boot**: the loader needs a legacy BIOS.
- **Run-time control for the init system**, planned over the native channels.
- **USB and NVMe**: without them, most real machines have no keyboard, mouse or disk the kernel can drive.

## Was it worth it?

As an operating system, it's a hobby project: one CPU, no USB, and a TCP without congestion control. But it does run a desktop with a tiling compositor, an editor with a language server, and a C++ compiler that can build kernel modules for the kernel it runs on.

As a test of a library, it did its job. Every layer of the kernel pushed on a different part of ca: the allocator interface, the error model, formatting, containers, the system call layer, the dynamic loader. The parts that held up, I can now defend with a working kernel as evidence. The parts that didn't are known now, each with the concrete situation that exposed it, which is the most useful kind of bug report a library can get.

And one lesson wasn't about ca at all. It was how much of an operating system is *compatibility*: a large part of the kernel's code exists so that programs written for Linux or FreeBSD find what they expect. That compatibility is also what made the system testable, because every program that runs on both sides turns the other side into an oracle.
