# What a kernel taught a library

*Part 11 of **Building an operating system, explained**, a series on writing an x86-64 operating system from scratch in C++.*

Part 1 explained why this operating system exists: as a test for **ca**, my C++ library that replaces the standard library. ca makes promises: no hidden memory allocation, no hidden failure, nothing borrowed from the C library. A kernel is the one place where none of those promises can lean on anything else. If a library's design works there, it works anywhere.

This last part gives the verdict: which of ca's ideas held up in a kernel, and why; what was missing; and how a system this size was tested. Each section starts from the general idea, so it can be read without knowing ca.

## What held up

### Errors as values

Every program has to deal with operations that can fail: a file that doesn't exist, a disk that's full, memory that runs out. Languages and libraries handle that in three main ways:

<figure class="diagram">
<svg viewBox="0 0 760 290" role="img" aria-label="Three error styles: errno, a global set on failure and easy to forget; exceptions, invisible in the function's signature; result values, which the caller must check before using the value">
<rect x="10" y="20" width="240" height="250" rx="8" class="box"/>
<text x="130" y="48" text-anchor="middle" class="title">errno (C)</text>
<text x="26" y="80" class="small mono">int fd = open(path, ...);</text>
<text x="26" y="100" class="small mono">if (fd &lt; 0) ... errno</text>
<text x="26" y="140" class="small">returns -1 and sets a global</text>
<text x="26" y="160" class="small">variable; nothing forces the</text>
<text x="26" y="180" class="small">caller to look, and the next</text>
<text x="26" y="200" class="small">call may overwrite it</text>
<rect x="260" y="20" width="240" height="250" rx="8" class="box"/>
<text x="380" y="48" text-anchor="middle" class="title">exceptions (C++)</text>
<text x="276" y="80" class="small mono">auto f = open(path);</text>
<text x="276" y="100" class="small mono">// may throw, or not</text>
<text x="276" y="140" class="small">the failure jumps up the stack</text>
<text x="276" y="160" class="small">to a handler; the signature</text>
<text x="276" y="180" class="small">doesn't say it can fail, and</text>
<text x="276" y="200" class="small">a kernel can't support the</text>
<text x="276" y="220" class="small">runtime machinery easily</text>
<rect x="510" y="20" width="240" height="250" rx="8" class="accent"/>
<text x="630" y="48" text-anchor="middle" class="title">result values (ca)</text>
<text x="526" y="80" class="small mono">ca::result&lt;file&gt; f =</text>
<text x="550" y="100" class="small mono">open(path);</text>
<text x="526" y="120" class="small mono">if (!f)</text>
<text x="550" y="140" class="small mono">return f.propagate();</text>
<text x="526" y="180" class="small">the failure is part of the</text>
<text x="526" y="200" class="small">return type; using the value</text>
<text x="526" y="220" class="small">without checking it first</text>
<text x="526" y="240" class="small">doesn't compile</text>
</svg>
<figcaption>Three ways to report failure. ca uses the third, which is also what Rust and Zig do.</figcaption>
</figure>

The kernel has no exceptions and no `errno`. Every function that can fail returns a `ca::result`: either a value, or an error. The caller checks it, and if it can't handle the error, passes it up with `.propagate()`. That goes on until a system call returns the error to the program as a negative number (`-errno`, part 5).

One detail makes this very smooth: ca's error codes *are* Linux's error numbers. So a failure deep in ext2, "no space left on device", travels up through the file layer and the system call, and reaches the program as exactly the code it expects, with no translation table anywhere. And when I read a kernel function, its failure modes are written in its signature.

**Checked access** completes the picture. Dereferencing a `result` or an `optional` (a value that may be absent) without checking it first is a **compile-time error**, and if an access is still wrong at run time, the program traps on the spot instead of reading garbage. It's strict in daily use, and it catches real bugs. It also led to three rules I now follow in every piece of ca code: check every result before using it, know that emplacing a value into an optional makes it "unchecked" again, and remember that two calls returning optionals give two different optionals, so check the one you use.

### Containers that take an allocator

Most C++ containers (lists, maps, dynamic arrays) allocate memory behind your back with `new`, which calls `malloc`, which doesn't exist in a kernel. ca's containers instead **name their allocator**: every container is told where its memory comes from. An allocator is anything with two functions, `allocate(size, alignment)` and `deallocate(block, alignment)`.

<figure class="diagram">
<svg viewBox="0 0 760 240" role="img" aria-label="Allocator interface: the same ca containers use the kernel's frame and heap allocators in the kernel, and mmap-backed allocators in user programs">
<defs><marker id="m11a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="230" y="20" width="300" height="60" rx="8" class="accent"/>
<text x="380" y="46" text-anchor="middle" class="small">ca::map, ca::hashmap, ca::dynamic_array, strings</text>
<text x="380" y="66" text-anchor="middle" class="small muted">the same code everywhere</text>
<path d="M330,80 L200,136" class="line" marker-end="url(#m11a)"/>
<path d="M430,80 L560,136" class="line" marker-end="url(#m11a)"/>
<text x="380" y="118" text-anchor="middle" class="small">allocate / deallocate</text>
<rect x="40" y="140" width="320" height="70" rx="8" class="primary"/>
<text x="200" y="162" text-anchor="middle" class="small">in the kernel: frame_allocator</text>
<text x="200" y="180" text-anchor="middle" class="small">(whole pages) and heap_allocator</text>
<text x="200" y="200" text-anchor="middle" class="small muted">two small classes, part 3</text>
<rect x="400" y="140" width="320" height="70" rx="8" class="primary"/>
<text x="560" y="174" text-anchor="middle" class="small">in programs: ca's own heap,</text>
<text x="560" y="194" text-anchor="middle" class="small">getting its pages from mmap</text>
</svg>
<figcaption>One interface between containers and memory, so the kernel can use the same containers as programs.</figcaption>
</figure>

Making ca's containers work in ring 0 took two small classes with no state: one over the page allocator, one over the heap (part 3). From then on, the kernel used the same maps, hash maps, dynamic arrays and strings as user programs, and I almost never wrote a data structure by hand. That's the strongest evidence that ca's rule, "every container names its allocator", is worth the extra words it costs.

### One way to write text anywhere

ca's formatting, `ca::format_to(writer, "{}", ...)`, works with any **writer**: anything with a `write` method that takes bytes. So the same formatting code produces text for very different destinations. The kernel console is a writer that copies to both the serial port and the screen; `/proc` files (part 6) are produced by formatting into a memory buffer; and kernel types print themselves with a `display` method, which a writer calls. Formatting in the kernel looks exactly like formatting in a user program.

### Taking only what you need

Most of ca is templates and inline functions in headers, organized in **layers**: 1 primitives, 2 vocabulary types (result, optional, strings views), 3 the Linux system interface, 4 allocators, 5 collections, 6 resources (file I/O, printing). The kernel uses layers 1, 2, 4 and 5 freely. From layer 3, it only takes constants and types: for example `ca::sys::terminal_settings`, which is Linux's `termios` layout, used by the kernel's terminals as is. The parts of layer 3 that call Linux are never used by the kernel, and the linker's `--gc-sections` option (drop every function nobody calls) removes them entirely.

### Running the same programs on both sides

Because ca programs are static Linux executables, most of the OS's test programs also run on Linux. That made Linux an **oracle**: a test must pass on the real Linux first, and then it has to pass in the OS. When they disagree, the OS is wrong. We'll come back to this idea in testing.

<div class="keypoints">

In short

- Errors as values carry Linux's error numbers from deep in the kernel to programs, with no translation.
- Containers that name their allocator let the kernel use the same data structures as programs.
- A single writer interface formats text for the screen, the serial port and `/proc`.
- The same binaries run on Linux and on the OS, which turns Linux into a reference to test against.

</div>

## What was missing

Every time the kernel or a program needed something ca didn't have, it was written down as a **gap**, instead of being quietly worked around. There are around thirty so far, in a few kinds.

**Missing error codes.** ca's list of errors lacked some that only a kernel tends to *produce*: "read-only file system" (`EROFS`), "argument list too long" (`E2BIG`), "no such device" (`ENODEV`), "file too large" (`EFBIG`), and most of the socket ones. The kernel defines them locally. Small, but it shows that ca's error set had been built from what a *program* usually receives, not what a kernel has to return.

**Missing wrappers.** ca wraps Linux's system calls in typed functions, and some weren't there: reading pending signals, waiting for one (`sigsuspend`), alternative signal stacks, the stopped and continued states of `waitpid`, the calls behind timers and event counters, shared memory files, and others. The test programs make those calls with ca's raw system call function and their own structures. It turns out that writing a POSIX shell and a test suite for signals is a very efficient way to find every missing corner of a system call library.

**Missing utilities.** A few small, general pieces: reading little-endian and big-endian numbers from bytes (ext2, the partition table and the TrueType reader each have their own), and comparing ASCII text without regard to case (the proxy has one). Those belong in a general library. Most of the code the system needed doesn't, though: a file system, a partition table's checksum or password hashing are the system's own business, not ca's.

**Design issues.** These are the most interesting, because they question how something in ca works:

- **Short strings live inside the object.** `ca::str` keeps up to 23 characters inside the string object itself, without allocating (a common optimization). The catch: a *view* of such a string points inside the object, so it dies with it, which bit the shell. The shell kept its texts alive in an arena (a memory region freed all at once) to work around it.
- **`ca::array` can't be initialized with more than about 256 elements**, because its constructor expands into nested expressions beyond the compiler's nesting limit.
- **ca's dynamic loader can't serve the kernel.** The code that loads shared libraries (applying relocations, looking up symbols, running constructors) is tied to file descriptors and `mmap`. So the kernel's module loader (part 6) has its own copy, built on ca's ELF readers. Separating the loading logic from the way memory is obtained would let both share it.
- **The reason for a trap is dropped.** When a check fails, `ca::trap("reason")` runs an invalid instruction, but in the kernel the reason text is lost: the trap shows up as "invalid opcode", and a separate tool has to map the address back to the check. A hook to report the reason would make every trap explain itself.
- **No printf with a format chosen at run time.** ca's `printf` checks its format string at compile time, which is safer, but the shell's `printf` command gets its format from the user, so it renders by hand.

**FreeBSD's calls and constants.** ca's system call layer is generated from a description of the system calls, and the generator only has a Linux backend. So the FreeBSD compatibility layer's numbers, structure layouts and constants (part 5) were written by hand. That wasn't a flaw in ca's design: ca was designed from the start to be as platform-independent as possible and to always provide an alternative, and FreeBSD support in ca was always planned. It was a matter of motivation. As I wrote code, especially in ca's system layer, I was progressing on features faster and faster, and had less and less downtime, the time I'd otherwise spend revisiting code already in the library for marginal improvements. A second backend for the generator is exactly that kind of work.

Some of these have already been answered in ca since they were found. For example, ca's heap was split into an engine with a pluggable source of pages, which is what the kernel heap now uses. The rest is a to-do list for the library, written by its most demanding user.

## How it was tested

A system this size can't be tested by booting it and looking around. The testing comes in layers, from inside the kernel to whole scripted sessions checked against outside references.

<figure class="diagram">
<svg viewBox="0 0 760 300" role="img" aria-label="Testing layers: boot checks inside the kernel; scripted boots driving QEMU; host oracles checking the results; leak checks; mutation testing checking the tests themselves">
<rect x="20" y="20" width="720" height="44" rx="6" class="accent"/>
<text x="36" y="47" class="small"><tspan class="title">mutation testing</tspan>: break the code on purpose, and check that a test notices</text>
<rect x="60" y="76" width="640" height="44" rx="6" class="primary"/>
<text x="76" y="103" class="small"><tspan class="title">oracles and leak checks</tspan>: compare with Linux, e2fsck, HarfBuzz...; count free pages</text>
<rect x="100" y="132" width="560" height="44" rx="6" class="primary"/>
<text x="116" y="159" class="small"><tspan class="title">scripted boots</tspan>: QEMU driven by scripts, typing, clicking, reading</text>
<rect x="140" y="188" width="480" height="44" rx="6" class="box"/>
<text x="156" y="215" class="small"><tspan class="title">boot checks</tspan>: the kernel tests its own parts at boot</text>
<text x="380" y="270" text-anchor="middle" class="small muted">from the bottom up: each layer tests more of the system at once, and the top one tests the tests</text>
</svg>
<figcaption>The layers of testing, from the kernel checking itself to checking that the tests can fail.</figcaption>
</figure>

### Boot checks

Built with `fbuild -t`, the kernel runs checks on its own parts at boot: the page allocator, the heap, a breakpoint going through the interrupt table, threads and preemption, every disk (bulk reads compared with one-by-one reads, concurrent readers, writing and reading back on disks other than the boot disk), the AML interpreter (part 6) on a compiled test table, the block cache on an in-memory disk that counts its accesses, and the ChaCha20 random generator against the official test vector from its specification. Without `-t`, nothing calls the checks, and the linker drops them from the kernel.

### Scripted boots

Most tests run the whole system. A tool called `qtui` boots QEMU with `-snapshot` (so the disk is never modified), types commands into the guest through QEMU's control protocol, splits the serial output into one entry per command, and follows a `.qt` script. Here's one, from the proxy's test (part 7):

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

Lines without `@` are typed into the guest. Lines with `@` are instructions to the driver: `@expect` waits for a pattern in the serial output (and fails the test after the timeout), `@host` runs a command on the host machine, here a small Python client making HTTP requests to the proxy through QEMU's port forwarding. Other instructions click with the virtual tablet, press keys one at a time, or take a screenshot. The last two lines check that a request trying to escape the site's directory (`/../etc/passwd`) is refused.

There are scripts like this for the shell, signals, file systems, ext2, sockets, the network, pseudo terminals, the screen, fonts, the compositor, the editor, the init system, logins, homes, kernel modules, FreeBSD and the toolchain.

### Oracles

Checking that something "looks right" is weak. Much better is an **oracle**: an independent program that knows the right answer. Wherever one exists, the tests ask it:

| What the OS produced | Checked by |
|---|---|
| ext2 file systems it wrote | `e2fsck -fn` and `debugfs`, Linux's own ext2 tools |
| partition tables | `sgdisk -v` |
| password hashes | Python's `hashlib` |
| font shaping | HarfBuzz: 44,604 strings per font, 0 differences |
| the FreeBSD system calls | FreeBSD's own `/rescue` programs |
| every test program that runs on both | Linux itself |

### Leak checks

A **memory leak** is memory that's allocated and never given back. In a kernel, leaks add up until the machine runs out. The kernel shell's `mem` command prints the exact number of free pages, so the tests run the same operation several times with `mem` in between, and the number must not move. Loading and unloading kernel modules four times over, or running the compositor's native-client test three times in a row, must leave memory exactly where it was.

### Testing the tests

A test that passes proves little if it would also pass when the code is broken. So a test only counts once I've seen it **fail**. For most features, I broke the code on purpose (removed a check, skipped taking a lock, left a section writable that should be read-only, treated shared pages as copy-on-write) and confirmed that a test caught it. This is called **mutation testing**. Checking the tests this way, and checking that their expected answers came from somewhere other than the code being tested, is where I used AI the most (part 12).

<figure class="diagram">
<svg viewBox="0 0 760 210" role="img" aria-label="Mutation testing: the real code passes the test; a deliberately broken copy must fail it; if the broken copy passes, the test is too weak">
<defs><marker id="m11b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="20" y="30" width="200" height="50" rx="6" class="primary"/><text x="120" y="60" text-anchor="middle" class="small">the real code</text>
<rect x="20" y="120" width="200" height="50" rx="6" class="accent"/><text x="120" y="142" text-anchor="middle" class="small">a copy with one check</text><text x="120" y="160" text-anchor="middle" class="small">removed on purpose</text>
<path d="M220,55 L306,90" class="line" marker-end="url(#m11b)"/>
<path d="M220,145 L306,110" class="line" marker-end="url(#m11b)"/>
<rect x="310" y="75" width="140" height="50" rx="6" class="box"/><text x="380" y="105" text-anchor="middle" class="small">the test</text>
<path d="M450,90 L536,55" class="line" marker-end="url(#m11b)"/>
<path d="M450,110 L536,145" class="line" marker-end="url(#m11b)"/>
<text x="550" y="50" class="small">must pass</text>
<text x="550" y="70" class="small muted">on the real code</text>
<text x="550" y="140" class="small">must fail</text>
<text x="550" y="160" class="small muted">on the broken copy; if it passes,</text>
<text x="550" y="178" class="small muted">the test is too weak</text>
</svg>
<figcaption>Mutation testing checks the test, not the code.</figcaption>
</figure>

The users-and-groups test went through this for 36 separate checks, one at a time. The kernel's protections went one step further: special **scratch kernels**, built with deliberate misbehavior (overflowing a stack, executing a user page, reading user memory from the kernel), were booted to prove that guard pages, NX, SMEP and SMAP (part 3) actually fire.

### Release builds too

Every change is built and booted in release mode (optimized) as well as debug before it's called done. The optimizer and `-Werror` find problems debug builds don't, like a variable captured by a function but only used in a debug-only path.

<div class="keypoints">

In short

- The kernel checks its own parts at boot; scripts then drive whole boots in QEMU.
- Independent tools (Linux, e2fsck, HarfBuzz, FreeBSD's programs) act as oracles for the right answers.
- Free-page counts catch leaks; breaking code on purpose proves the tests can fail.

</div>

## The biggest gaps

Every part ended with what's missing. The largest items:

- **More than one processor (SMP).** Everything so far runs on one CPU. Using several means one run queue and heap per processor, telling the other processors when page tables change (**TLB shootdowns**: each processor caches translations, part 3), and per-processor descriptor tables. It's the largest piece of work, and the one the code was structured to allow.
- **A native file system** alongside ext2, the next storage step. ext2 has no journal, so a crash in the middle of a write can leave it inconsistent.
- **UEFI boot.** The boot loader of part 2 needs a legacy BIOS, which modern machines are dropping.
- **Run-time control of the init system**, planned over the native channels.
- **USB and NVMe.** Without them, most real machines have no keyboard, mouse or disk the kernel can drive.

## Was it worth it?

As an operating system, it's a hobby project: one CPU, no USB, and a TCP without congestion control. But it does run a desktop with a tiling compositor, an editor with a language server, and a C++ compiler that can build kernel modules for the kernel it runs on.

As a test of a library, it did its job. Every layer of the kernel pushed on a different part of ca: the allocator interface, the error model, formatting, containers, the system call layer, the dynamic loader. The parts that held up, I can now defend with a working kernel as evidence. The parts that didn't are known now, each with the concrete situation that exposed it, which is the most useful kind of bug report a library can get.

And one lesson wasn't about ca at all. It was how much of an operating system is **compatibility**: a large part of the kernel's code exists so that programs written for Linux or FreeBSD find what they expect. That compatibility is also what made the system testable, because every program that runs on both sides turns the other side into an oracle.

There is one more part in the series, a personal one, about the project rather than the system: [The parts I didn't say out loud](os-learn-12-personal.html).
