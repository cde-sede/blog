# An operating system to prove a library

*Part 1 of a series on writing an x86-64 operating system from scratch in C++, without libc and without the standard library.*

For a while now I've been writing **ca**, a C++ library with a stubborn set of rules: no standard library, no exceptions, no RTTI, no libc. Errors are values (`ca::result`). Every container names the allocator it takes its memory from. Anything that can't fail in a correct program traps instead of throwing. The whole point is that every cost is visible: no hidden allocation and no hidden failure.

Rules like these are easy to state and easy to break by accident. A library can claim it doesn't need the C runtime while quietly relying on `malloc` being there, on `mmap` working, or on someone having set up thread-local storage before `main`. I wanted a test that would catch all of that, and the harshest one I could think of was a kernel.

A kernel has nothing. No `malloc` until you write one, no `mmap` because you *are* `mmap`, no threads until you build a scheduler, no files, no clock. If ca's maps, strings and formatting work in ring 0 on a heap I wrote myself, the library is honest about what it depends on. If they don't, I find out exactly where.

So on October 21st I started an operating system. This series is about what came out of it.

## What it runs today

Here is a boot on the kernel's own text console, followed by a shell loading a TrueType font into it (that last line is the console drawing ligatures):

![The boot log on the kernel console](images/os/boot-log.png)

And here is the same system running its compositor, with a shell in a window and a paint program drawing through a native window protocol.

![The compositor with a paint program](images/os/desktop-paint.png)

Apart from the fonts, everything in those two pictures is code from this project, running on ca. Nothing comes from Linux, GRUB, glibc or libstdc++. Roughly:

- **A BIOS boot loader** in two stages, which goes from real mode straight to long mode and hands the kernel a contract written as macros that both the assembly and the C++ read.
- **A preemptive kernel** for one CPU: a buddy page allocator, a slab heap behind ca's allocator interface, copy-on-write `fork`, an out-of-memory killer, guard pages, NX, SMEP and SMAP.
- **The Linux system call ABI** (a large subset of it), so static Linux programs run unchanged. A program built for my Linux desktop runs in the OS as is. So do static FreeBSD 14 programs: the real `/rescue` binaries, `sh`, `ls`, `tar` and friends.
- **Storage**: legacy ATA with DMA, AHCI, virtio-blk, MBR and GPT, a block cache, tmpfs, `/proc`, and ext2, which is a kernel module loaded on first mount.
- **An ACPI AML interpreter**, because routing PCI interrupts properly needs one.
- **Networking**: virtio-net, ARP, IPv4, ICMP, UDP, TCP, DHCP and AF_UNIX sockets, all written for this kernel.
- **Graphics**: virtio-gpu, a framebuffer console with escape sequences and TrueType fonts with ligatures, pseudo terminals, and a compositor with tiling, virtual desktops, shadows and animations.
- **Userland**: an init in the style of systemd, a login screen, user accounts with password hashing, a shell that mixes POSIX sh with a scripting language, a modal text editor with LSP and tree-sitter support, a reverse proxy, and GCC 16.2 running inside the OS, which can build ca programs and kernel modules there.

None of it is complete, and I'll be upfront about what's missing in every article. It runs on a single CPU, there's no USB, and ext2 has no journal. But it's a real system: it boots from its own GPT disk, keeps your files across reboots, and can install itself onto another disk.

## The rules

The project has a few rules, and the rest of the series is mostly about what they cost.

**Nothing from libc or the C++ standard library.** Not in the kernel, not in user programs. User programs start on ca's own freestanding runtime, which reads `argc`, `argv`, the environment and the auxiliary vector off the initial stack and sets up TLS itself.

**ca types everywhere.** Fallible functions return `ca::result` and errors are passed up with `.propagate()`. The kernel uses ca's `map`, `hashmap`, `dynamic_array`, `intrusive_list`, `inline_str`, `bit_array` and `atomic`, and formats its log with `ca::format_to`.

**When ca is missing something, write it down.** Every time the kernel needs something ca doesn't have, it's recorded as a gap in the library instead of being worked around silently. That list of gaps is the real output of the experiment, and the last article goes through it.

To give you a feel for the style, here is `cat`, minus the includes and the handling of `-`:

```cpp
# filename: user/cat.cpp
static auto copy(const int fd, const char* const name) noexcept -> bool {

	ca::byte buffer[4096];
	for (;;) {
		const ca::result<ca::usz> read = ca::sys::read(fd, ca::span<ca::byte>{buffer, sizeof(buffer)});
		if (!read) {
			static_cast<void>(ca::print(ca::io::err(), "cat: {}: {}\n", name, read.error()));
			return false;
		}
		if (*read == 0U)
			return true;
		if (!ca::sys::write_all(1, ca::span<const ca::byte>{buffer, *read}))
			return false;
	}
}

auto main(int argc, char** argv, char**) -> int {

	if (argc < 2)
		return copy(0, "standard input") ? 0 : 1;
	int status = 0;
	for (int index = 1; index < argc; ++index) {
		ca::result<ca::fs::descriptor> file = ca::fs::descriptor::open(argv[index]);
		if (!file) {
			static_cast<void>(ca::print(ca::io::err(), "cat: {}: {}\n", argv[index], file.error()));
			status = 1;
			continue;
		}
		if (!copy(file->native(), argv[index]))
			status = 1;
		static_cast<void>(file->cleanup());
	}
	return status;
}
```

There's no `errno`, no `FILE*`, and nothing hidden behind a destructor: the descriptor is closed by an explicit `cleanup()`. `*read` on a result that hasn't been checked is a compile-time error, and an access that's still wrong at run time traps.

This binary is a plain static Linux executable. It runs on my desktop and in the OS without being rebuilt, which shaped how everything was tested: for most kernel features, the test program runs on Linux first, and Linux is the oracle. If `sharetest` passes 52 checks on Linux and 51 in my kernel, the bug is mine.

## How big it is

The system itself, the part that exists to test ca, in lines of code (counted with cloc: blank lines and comments left out):

| Part | Lines of C++ and assembly |
|---|---|
| ca, the library | about 62,000 |
| The kernel (with its boot checks) | about 37,000 |
| Boot loader | about 560 lines of assembly |

And what tests it:

| Part | Lines |
|---|---|
| Test programs run inside the OS (`user/tests`) | about 8,500 of C++ |
| Test tooling on the host (QEMU driver, image builders, oracles) | about 2,000 of Python and shell |
| Test scripts driving whole boots (`.qt` files) | about 3,800 |

Userland is counted apart, because a good part of it isn't there to exercise the kernel: it's software I wrote mainly for my own daily use, which happens to run on this OS too. The programs and libraries in the OS's tree (the init system, the compositor, the login screen, the small tools, the old POSIX shell) are about 24,000 lines. The shell, fsh, is about 10,000 lines and the editor, offcut, about 73,000. Both live in their own trees, build for Linux as well, and are what I actually use. funcbuild, the build tool, is a separate project of its own.

The kernel splits up like this, roughly: processes and system calls are the biggest part (12k lines, a lot of it Linux and FreeBSD compatibility), then the console, the drivers and the file systems at about 4k each, then ACPI and networking at about 3.5k and 3.3k.

## Building and running it

The build doesn't use make. It's a script in **funcbuild**, my build language (`.fb` files): a typed, functional language with a parallel build graph, and a project of its own. One command builds the boot loader, the kernel, the kernel modules, ca twice (once with kernel flags and once for user space), every user program, an initrd and a root file system, then puts it all on a 4 GiB GPT disk image and boots it in QEMU:

```bash
fbuild -R        # build, install into build/disk.img, boot it in QEMU
fbuild -R -r     # the same in release mode
fbuild -R -g     # wait for gdb on :1234
```

The QEMU machine gets a virtio-gpu display, a virtio tablet (absolute pointer, so no mouse grab), a virtio-net card on QEMU's user network with a few ports forwarded from the host, and 512 MiB of memory, mostly because `cc1plus` wants it.

Testing is mostly whole-system: a small driver boots QEMU with `-snapshot`, types commands through the monitor, waits for patterns on the serial log and takes screenshots. All the pictures in this series come from those test runs. I'll come back to testing in the last part, because it shaped the code more than I expected.

## A note on scope

This isn't a Linux clone, and it isn't trying to be a production kernel. Where it copies Linux, it does so because existing programs then work unchanged, and because Linux is a precise oracle to test against. Where it does its own thing (system call namespaces, asynchronous calls, a shared-memory screen protocol, native message channels), it says so, and the articles explain why.

It's also single-CPU on purpose. Scheduler state is protected by turning interrupts off, which is only correct with one CPU. SMP is the largest piece of work left: per-CPU run queues, TLB shootdowns, per-CPU descriptor tables. The design keeps it possible (locks are spinlocks even though nothing contends them yet, and the heap is pinned per CPU through one binding), but none of it is done.

I used AI on this project, and in some places a lot: for the tests, for user programs, and for ca's boilerplate and its constants. It didn't write a single complete file of the kernel. Part 12 goes through where it was used and where it wasn't.

## The plan

Each article takes one layer, from the first instruction the BIOS runs up to the compositor, and spends most of its time on the parts that aren't in the usual tutorials:

- **Booting** without GRUB: unreal mode, E820, and going to 64-bit mode without stopping in protected mode.
- **Memory**: a buddy allocator that satisfies ca's allocator interface, and what it means for every ca container to work in ring 0.
- **Threads and interrupts**: a six-push context switch, locks that take a lambda, and a bug in the idle loop that made every disk request cost a millisecond.
- **System calls**: the Linux ABI, a FreeBSD personality, and a numbering scheme where any call can be made asynchronous.
- **Storage**: drivers, a block cache, a VFS, and ext2 as a loadable module.
- **Networking**: TCP in a single kernel thread.
- **Graphics**: from the BIOS font to anti-aliased ligatures in the kernel console and a compositor.
- **Userland**: init, login, the shell, the editor, and GCC running inside the OS.
- **funcbuild**: the language that builds the OS and configures, scripts and half-runs everything in it.
- **Lessons**: what ca was missing, and how the tests were built.
- **And a personal one**: what it was like to build, said out loud.
