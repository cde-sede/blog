# What an operating system is, and why I wrote one

*Part 1 of **Building an operating system, explained**, a series on writing an x86-64 operating system from scratch in C++. You don't need to know how a kernel works to read it: every idea is introduced before it's used.*

Most programmers use an operating system every minute of the day without ever looking inside one. You open a file, and bytes come back. You start two programs, and both seem to run at the same time. You plug in a network cable, and a web page loads. Somewhere underneath, a piece of software is making all of that happen, and it's usually treated as a black box.

This series opens the box. Over eleven parts, I'll go through an operating system I wrote from scratch, from the first instruction the computer runs when it powers on up to a graphical desktop with windows, a text editor and a C++ compiler. Each part explains the ideas first, with diagrams, and then shows how this particular system puts them into practice.

But first: why would anyone write an operating system in the first place? In my case, the answer is a library.

## A library with strict rules

For a while now I've been writing **ca**, a C++ library. A library is a collection of reusable code: containers like lists and maps, text formatting, functions to read files, and so on. Every language ships with one. C has **libc** (the C standard library, with `printf`, `malloc`, `fopen`), and C++ adds its own standard library on top (`std::vector`, `std::string`, `std::map`).

ca replaces both, and it follows a stubborn set of rules:

- **No C standard library and no C++ standard library.** ca doesn't use them, not even quietly underneath.
- **No exceptions.** In standard C++, a function that fails can *throw* an exception, which jumps out of the function and up through its callers until someone catches it. ca doesn't do that. A function that can fail returns its error as an ordinary value, of type `ca::result`.
- **Every container says where its memory comes from.** A `std::vector` takes memory from a global heap you never see. A ca container names its *allocator*, the object it asks for memory, in its type.
- **Anything that can't fail in a correct program stops the program instead.** Reading past the end of an array is a bug, not an error to recover from. ca *traps*: it stops the program on the spot, at the exact place the bug happened.

The common thread is that nothing is hidden. If a function allocates memory, you can see it. If it can fail, its return type says so.

### What "errors as values" looks like

Here's the difference between the two styles of error handling, since it comes up in every part of the series:

<figure class="diagram">
<svg viewBox="0 0 760 270" role="img" aria-label="Exceptions jump over the caller, while a result value is returned to the caller, which checks it">
<defs><marker id="m1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker><marker id="m1b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head accent-head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<text x="180" y="22" text-anchor="middle" class="title">With exceptions</text>
<text x="570" y="22" text-anchor="middle" class="title">With a result value</text>
<rect x="60" y="40" width="240" height="44" rx="6" class="box"/>
<text x="180" y="67" text-anchor="middle">main() catches</text>
<rect x="60" y="110" width="240" height="44" rx="6" class="box"/>
<text x="180" y="137" text-anchor="middle">load_config()</text>
<rect x="60" y="180" width="240" height="44" rx="6" class="box"/>
<text x="180" y="207" text-anchor="middle">open_file() throws</text>
<path d="M300,202 C350,202 350,62 320,62 L302,62" class="line accent-line" marker-end="url(#m1b)"/>
<text x="356" y="137" class="small muted">jumps</text>
<text x="356" y="153" class="small muted">over it</text>
<rect x="450" y="40" width="240" height="44" rx="6" class="box"/>
<text x="570" y="67" text-anchor="middle">main() checks</text>
<rect x="450" y="110" width="240" height="44" rx="6" class="box"/>
<text x="570" y="137" text-anchor="middle">load_config() checks</text>
<rect x="450" y="180" width="240" height="44" rx="6" class="box"/>
<text x="570" y="207" text-anchor="middle">open_file() returns</text>
<path d="M570,180 L570,156" class="line accent-line" marker-end="url(#m1b)"/>
<path d="M570,110 L570,86" class="line accent-line" marker-end="url(#m1b)"/>
<text x="580" y="172" class="small muted">result: "file not found"</text>
<text x="580" y="102" class="small muted">result: "file not found"</text>
<text x="180" y="252" text-anchor="middle" class="small muted">the middle function never sees the error</text>
<text x="570" y="252" text-anchor="middle" class="small muted">every step sees it and passes it on</text>
</svg>
<figcaption>An exception skips the functions in between. A result value travels back through each one.</figcaption>
</figure>

With exceptions, `load_config` doesn't mention that it can fail, and it doesn't have to handle anything: the exception flies over it. That's convenient, but it also means you can't tell, by reading `load_config`, which of its lines might suddenly leave the function. With a result, each function receives the error and passes it on explicitly (ca calls that `.propagate()`). It's more typing, and every way a function can fail is right there in the code.

<div class="keypoints">

In short

- ca is a C++ library that replaces both the C and the C++ standard libraries.
- It returns errors as values instead of throwing exceptions, names the allocator of every container, and stops the program at the first sign of a bug.
- The goal is that every cost (memory, failure) is visible in the code.

</div>

## The harshest test for a library

Rules like "ca doesn't depend on the C library" are easy to write down and easy to break by accident. A library can claim it doesn't need libc while quietly relying on things that libc and the operating system set up for every program before `main` even starts:

- a working `malloc`, so memory can be allocated;
- the operating system's `mmap`, which hands a program fresh pages of memory;
- *thread-local storage*, a small area of memory each thread gets for its own private variables, which someone must create before the program's first line runs.

On a normal computer, all of that is simply there, so a library that secretly depends on it will never notice. I wanted a test that would catch it, and the harshest one I could think of was a **kernel**.

A kernel is the program at the very bottom of an operating system, and it has *nothing*. There's no `malloc` until you write one. There's no `mmap`, because the kernel is the one that implements `mmap` for everybody else. There are no threads until you write a scheduler, no files until you write a file system, no clock until you program the timer chip. If ca's maps, strings and text formatting work inside a kernel, on a memory allocator I wrote myself, then the library is honest about what it depends on. If they don't, I find out exactly where.

So on October 21st, I started an operating system.

## What an operating system actually does

Before going further, let's agree on what an operating system *is*, because the word covers a lot.

A computer, seen from software, is a processor (the CPU), some memory (RAM), and devices: a disk, a screen, a keyboard, a network card. All of them are shared. There's one CPU (or a few) but dozens of programs that want to run. There's one disk, but every program wants its own files. There's one screen, but several windows.

The operating system's core job is to **share the hardware between programs, safely**, and to give programs nicer things to work with than raw hardware:

| Raw hardware | What the operating system turns it into |
|---|---|
| A CPU that runs one instruction stream | **processes** and **threads**, which all seem to run at once |
| Physical memory, a few GiB shared by all | a private **address space** per program |
| A disk made of numbered 512-byte sectors | **files** and **directories** with names |
| A network card that sends raw frames | **sockets** you can connect to a server |
| A grid of pixels | a text **console**, **terminals**, **windows** |

The part of the operating system that does this sharing is the **kernel**. Everything else (the shell you type commands into, the text editor, the compiler, the login screen) is ordinary programs, together called **userland** or **user space**.

### Two privilege levels

What stops an ordinary program from just writing to the disk directly, or reading another program's memory? The CPU itself. x86-64 processors have privilege levels called **rings**. The kernel runs in **ring 0**, where every instruction is allowed. Programs run in **ring 3**, where the CPU refuses the dangerous ones: talking to devices, changing how memory is mapped, turning interrupts off.

So when a program wants something only the kernel can do (open a file, send a packet, start another program), it asks the kernel through a **system call**: a special instruction that switches the CPU to ring 0 and jumps to a fixed entry point in the kernel. The kernel checks the request, does the work, and returns to ring 3 with the result.

<figure class="diagram">
<svg viewBox="0 0 760 380" role="img" aria-label="Layers of the system: programs in ring 3, system calls, the kernel in ring 0, then the hardware">
<defs><marker id="m1c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<text x="20" y="30" class="title">ring 3</text>
<text x="20" y="48" class="small muted">user space</text>
<rect x="130" y="14" width="140" height="50" rx="6" class="primary"/>
<text x="200" y="44" text-anchor="middle">shell</text>
<rect x="290" y="14" width="140" height="50" rx="6" class="primary"/>
<text x="360" y="44" text-anchor="middle">text editor</text>
<rect x="450" y="14" width="140" height="50" rx="6" class="primary"/>
<text x="520" y="44" text-anchor="middle">compiler</text>
<rect x="610" y="14" width="130" height="50" rx="6" class="primary"/>
<text x="675" y="44" text-anchor="middle">compositor</text>
<path d="M200,64 L200,92" class="line" marker-end="url(#m1c)"/>
<path d="M360,64 L360,92" class="line" marker-end="url(#m1c)"/>
<path d="M520,64 L520,92" class="line" marker-end="url(#m1c)"/>
<path d="M675,64 L675,92" class="line" marker-end="url(#m1c)"/>
<line x1="130" y1="122" x2="740" y2="122" class="line dashed"/>
<text x="20" y="127" class="small muted">system calls</text>
<text x="435" y="112" text-anchor="middle" class="small muted">read, write, open, fork, mmap, socket ...</text>
<text x="20" y="175" class="title">ring 0</text>
<text x="20" y="193" class="small muted">the kernel</text>
<rect x="130" y="140" width="610" height="130" rx="8" class="accent"/>
<rect x="145" y="155" width="135" height="46" rx="5" class="box"/>
<text x="212" y="183" text-anchor="middle">processes</text>
<rect x="295" y="155" width="135" height="46" rx="5" class="box"/>
<text x="362" y="183" text-anchor="middle">memory</text>
<rect x="445" y="155" width="135" height="46" rx="5" class="box"/>
<text x="512" y="183" text-anchor="middle">files</text>
<rect x="595" y="155" width="130" height="46" rx="5" class="box"/>
<text x="660" y="183" text-anchor="middle">network</text>
<rect x="145" y="210" width="580" height="46" rx="5" class="box"/>
<text x="435" y="238" text-anchor="middle">drivers: disk controllers, network card, display, keyboard, timer</text>
<path d="M435,270 L435,306" class="line" marker-end="url(#m1c)"/>
<text x="20" y="338" class="title">hardware</text>
<rect x="130" y="310" width="610" height="50" rx="8" class="box"/>
<text x="435" y="340" text-anchor="middle">CPU, RAM, disk, screen, keyboard, network card</text>
</svg>
<figcaption>Programs never touch the hardware. They ask the kernel through system calls, and the kernel drives the devices.</figcaption>
</figure>

That diagram is the map for the whole series. Each part takes one box, roughly from the bottom up.

<div class="keypoints">

In short

- The kernel shares the hardware between programs and turns it into processes, address spaces, files, sockets and screens.
- The CPU enforces the split: the kernel runs in ring 0 and can do anything, programs run in ring 3 and must ask.
- Asking is called a system call.

</div>

## What this system can do today

Here's a boot on the kernel's own text console. The last line is a shell loading a TrueType font into the console, which then draws ligatures (several characters, like `->`, drawn as one symbol):

![The boot log on the kernel console](images/os/boot-log.png)

And here's the same system running its compositor (the program that draws windows), with a shell in one window and a paint program in another:

![The compositor with a paint program](images/os/desktop-paint.png)

Apart from the fonts, everything in those two pictures is code from this project. Nothing comes from Linux, GRUB (the usual boot loader), glibc or libstdc++ (the usual C and C++ libraries). Here's what's in it, with a word on what each piece means. Every item gets a part of its own later:

- **A boot loader.** When a PC powers on, something has to load the kernel from the disk into memory and start it. Mine is about 560 lines of assembly. *(Part 2.)*
- **Memory management.** The kernel hands out physical memory, gives every program its own private view of memory, and shares memory between programs when it's safe. *(Part 3.)*
- **Threads and scheduling.** One CPU, many programs: the kernel switches between them hundreds of times a second so they all seem to run at once. *(Part 4.)*
- **System calls compatible with Linux.** The kernel answers system calls the way Linux does, so a program built for Linux runs on it unchanged. It also speaks FreeBSD's system calls, and some of its own. *(Part 5.)*
- **Storage.** Drivers for three kinds of disk controller, partition tables, a cache, and the ext2 file system, which lives in a kernel *module* loaded only when needed. *(Part 6.)*
- **Networking.** Ethernet, IP, UDP and TCP, all written for this kernel, so programs can open network connections. *(Part 7.)*
- **Graphics.** A text console, terminals, fonts with ligatures, and a compositor with tiling windows, shadows and animations. *(Part 8.)*
- **Userland.** A service manager that starts everything at boot, a login screen, user accounts, a shell, a text editor, and GCC, a real C and C++ compiler, running *inside* the OS. *(Part 9.)*

None of it is complete, and every part says what's missing. The system uses a single CPU, there's no USB, and the file system has no journal (so a crash at the wrong moment can leave it inconsistent). But it's a real system: it boots from its own disk, keeps your files across reboots, and can even install itself onto another disk.

## The rules of the project

The project has three rules, and the rest of the series is mostly about what they cost.

**1. Nothing from libc or the C++ standard library.** Not in the kernel, and not in programs either. Normally, a C program starts in a small piece of libc called the *C runtime*, which prepares the program's arguments and environment, sets up thread-local storage, and then calls `main`. ca has its own runtime that does the same job, so programs start without libc at all.

**2. ca types everywhere.** Errors are `ca::result` values. The kernel's data structures are ca's maps, hash maps, arrays and lists. The kernel's log messages are formatted with ca's formatting functions, the same ones a normal program uses.

**3. When ca lacks something, write it down.** Every time the kernel needs something ca doesn't have, it's recorded as a gap in the library, instead of being quietly worked around. That list is the real result of the experiment, and part 11 goes through it.

### A first program

To make this concrete, here's `cat`, the classic program that prints files, as it exists in this OS (without the includes and the handling of `-`):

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

If you've written C, the shape is familiar, but a few things are different. Let's walk through them:

- `ca::sys::read(...)` reads from a file into a buffer. It doesn't return a plain number of bytes, it returns a `ca::result<ca::usz>`: *either* a size, *or* an error.
- `if (!read)` asks "is this an error?". If so, `read.error()` is the error, printed as text ("file not found", "permission denied").
- `*read` gets the size out of the result. Here's the strict part: writing `*read` *before* checking it is a **compile-time error**. The compiler refuses to build a program that might use a value that isn't there. And if some access is still wrong when the program runs, it traps instead of reading garbage.
- There's no `errno`, the global variable C uses to report errors. The error is inside the result.
- There's no `FILE*` either, and the file is closed by an explicit `cleanup()` call, not by a destructor running behind your back.

<figure class="diagram">
<svg viewBox="0 0 760 170" role="img" aria-label="A result holds either a value or an error; reading the value requires checking first">
<defs><marker id="m1d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="20" y="45" width="200" height="80" rx="8" class="box"/>
<text x="120" y="78" text-anchor="middle" class="mono">ca::result&lt;usz&gt;</text>
<text x="120" y="102" text-anchor="middle" class="small muted">one or the other</text>
<path d="M220,70 L330,40" class="line" marker-end="url(#m1d)"/>
<path d="M220,100 L330,130" class="line" marker-end="url(#m1d)"/>
<rect x="335" y="14" width="190" height="52" rx="6" class="primary"/>
<text x="430" y="45" text-anchor="middle">a value: 4096</text>
<rect x="335" y="104" width="190" height="52" rx="6" class="accent"/>
<text x="430" y="135" text-anchor="middle">an error: EACCES</text>
<text x="545" y="36" class="small">*read gives 4096,</text>
<text x="545" y="54" class="small">only after if (read)</text>
<text x="545" y="126" class="small">read.error() gives</text>
<text x="545" y="144" class="small">"permission denied"</text>
</svg>
<figcaption>A result is a box with exactly one thing inside. The compiler makes you look before you take it out.</figcaption>
</figure>

One more thing about this `cat`: the compiled file is a plain Linux program. It runs on my Linux desktop *and* in my OS, without being rebuilt. That turned out to shape how the whole system was tested. For most kernel features, I'd write a test program, run it on Linux first, then run it in my OS. Linux is a trusted reference, an **oracle**: if a test passes 52 checks on Linux and 51 in my kernel, the bug is mine.

<div class="keypoints">

In short

- Programs in this OS start on ca's own runtime, not on libc.
- A `ca::result` holds a value or an error, and using it unchecked doesn't compile.
- The same program file runs on Linux and in this OS, which lets Linux act as the reference for every test.

</div>

## How big it is

Here's the size of the parts that exist to test ca, in lines of code (blank lines and comments not counted):

<figure class="diagram">
<svg viewBox="0 0 760 250" role="img" aria-label="Bar chart of lines of code: ca about 62,000, kernel about 37,000, test programs about 8,500, test scripts about 3,800, host tooling about 2,000, boot loader about 560">
<line x1="250" y1="20" x2="250" y2="222" class="grid"/>
<g><title>ca, the library: about 62,000 lines</title><rect x="250" y="24" width="440" height="24" rx="4" class="bar"/><text x="240" y="41" text-anchor="end">ca, the library</text><text x="698" y="41" class="small">62,000</text></g>
<g><title>The kernel: about 37,000 lines</title><rect x="250" y="58" width="262" height="24" rx="4" class="bar"/><text x="240" y="75" text-anchor="end">the kernel</text><text x="520" y="75" class="small">37,000</text></g>
<g><title>Test programs run in the OS: about 8,500 lines</title><rect x="250" y="92" width="61" height="24" rx="4" class="bar quiet"/><text x="240" y="109" text-anchor="end">test programs</text><text x="319" y="109" class="small">8,500</text></g>
<g><title>Whole-boot test scripts: about 3,800 lines</title><rect x="250" y="126" width="27" height="24" rx="4" class="bar quiet"/><text x="240" y="143" text-anchor="end">test scripts</text><text x="285" y="143" class="small">3,800</text></g>
<g><title>Test tooling on the host: about 2,000 lines</title><rect x="250" y="160" width="14" height="24" rx="4" class="bar quiet"/><text x="240" y="177" text-anchor="end">host test tooling</text><text x="272" y="177" class="small">2,000</text></g>
<g><title>Boot loader: about 560 lines of assembly</title><rect x="250" y="194" width="4" height="24" rx="2" class="bar"/><text x="240" y="211" text-anchor="end">boot loader</text><text x="262" y="211" class="small">560</text></g>
<text x="250" y="242" class="small muted">lines of code counted with cloc, without blank lines and comments</text>
</svg>
<figcaption>The system and the tests around it. The library, the kernel and the boot loader are the system; the three bars in between test it.</figcaption>
</figure>

Inside the kernel, the biggest part by far is processes and system calls (about 12,000 lines, much of it compatibility with Linux and FreeBSD). Then come the console, the drivers and the file systems at about 4,000 lines each, and ACPI (the part that reads the machine's hardware description) and networking at about 3,500 and 3,300.

Userland is counted apart, because much of it isn't there to exercise the kernel: it's software I wrote for my own daily use, which happens to run on this OS too. The programs and libraries in the OS's own tree (the service manager, the compositor, the login screen, the small tools) are about 24,000 lines. The shell, fsh, is about 10,000 and the editor, offcut, about 73,000. Both build for Linux as well, and they're what I actually use.

## How you build and run an operating system

You can't exactly double-click a kernel. To run it, you need a computer that will boot it, and while developing, that computer is almost always a **virtual machine**: a program that pretends to be a whole PC. I use **QEMU**. It emulates a processor, memory, a disk, a screen, a network card, and it boots from a **disk image**, a plain file on my real disk that QEMU presents to the virtual machine as its hard drive.

The build turns the source code into that disk image, and then starts QEMU on it:

<figure class="diagram">
<svg viewBox="0 0 760 230" role="img" aria-label="Build pipeline: sources are compiled into the boot loader, kernel, modules and programs, which are packed into a disk image that QEMU boots, writing its log to a serial file">
<defs><marker id="m1e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="10" y="80" width="120" height="60" rx="6" class="box"/>
<text x="70" y="106" text-anchor="middle">source</text>
<text x="70" y="126" text-anchor="middle" class="small muted">C++, assembly</text>
<path d="M130,110 L168,110" class="line" marker-end="url(#m1e)"/>
<rect x="172" y="10" width="170" height="40" rx="6" class="primary"/>
<text x="257" y="35" text-anchor="middle">boot loader</text>
<rect x="172" y="60" width="170" height="40" rx="6" class="primary"/>
<text x="257" y="85" text-anchor="middle">kernel</text>
<rect x="172" y="110" width="170" height="40" rx="6" class="primary"/>
<text x="257" y="135" text-anchor="middle">kernel modules</text>
<rect x="172" y="160" width="170" height="40" rx="6" class="primary"/>
<text x="257" y="185" text-anchor="middle">programs</text>
<path d="M342,110 L388,110" class="line" marker-end="url(#m1e)"/>
<rect x="392" y="70" width="150" height="80" rx="6" class="accent"/>
<text x="467" y="104" text-anchor="middle">disk.img</text>
<text x="467" y="124" text-anchor="middle" class="small muted">4 GiB, partitioned</text>
<path d="M542,110 L588,110" class="line" marker-end="url(#m1e)"/>
<rect x="592" y="70" width="158" height="80" rx="6" class="box"/>
<text x="671" y="104" text-anchor="middle">QEMU</text>
<text x="671" y="124" text-anchor="middle" class="small muted">a virtual PC</text>
<path d="M671,150 L671,186" class="line" marker-end="url(#m1e)"/>
<text x="671" y="208" text-anchor="middle" class="small">window + serial.log</text>
</svg>
<figcaption>One command goes from source code to a running virtual machine.</figcaption>
</figure>

The build isn't written with `make`. It's a script in **funcbuild**, a build language I wrote long before this OS existed, which part 10 covers. One command builds the boot loader, the kernel, the kernel modules, ca twice (once with the kernel's compiler settings and once for programs), every program, and the file systems, then puts it all on a 4 GiB disk image and boots it:

```bash
fbuild -R        # build, install into build/disk.img, boot it in QEMU
fbuild -R -r     # the same in release mode (optimized)
fbuild -R -g     # wait for a debugger before running the first instruction
```

The virtual machine gets 512 MiB of memory, a virtual graphics card, a virtual tablet for the mouse, and a virtual network card. It also gets a **serial port**, the oldest and simplest output device a PC has: the kernel writes text to it one byte at a time, and QEMU saves it to a file. Long before there's a screen driver, and even when everything else is broken, the serial log works. It's the kernel's lifeline.

Testing works the same way, without a human in front of the screen: a small driver program starts QEMU, types commands into the virtual machine, watches the serial log for the expected output, and takes screenshots. All the pictures in this series come from those test runs.

## What this isn't

This isn't a copy of Linux, and it isn't trying to be a production kernel. Where it behaves like Linux, it's because existing programs then work without changes, and because Linux makes a precise reference to test against. Where it does its own thing (numbered families of system calls, system calls that run in the background, a screen shared with programs through memory, its own message channels), the articles explain why.

It also runs on **one CPU**, on purpose. Modern PCs have several cores, and a kernel that uses them all has to deal with several of them touching the same data at the same instant. With one CPU, the kernel can protect its most important data simply by turning interrupts off for a moment, as part 4 explains. Supporting several CPUs is the biggest piece of work left. The code was written to keep it possible, but none of it is done.

And it wasn't written without help. I used AI on this project, and in some places a lot: for the tests, for user programs, and for ca's boilerplate and its constants. It didn't write a single complete file of the kernel. Part 12 goes through where it was used and where it wasn't.

## The road ahead

Each part takes one layer, from the bottom up:

1. **What an operating system is** (this part).
2. **Booting**: what happens between pressing the power button and the kernel's first line.
3. **Memory**: physical memory, virtual memory, and making ca's containers work inside the kernel.
4. **Threads and interrupts**: how one CPU runs many programs, how locks work, and a bug that made every disk read wait a millisecond.
5. **System calls**: how programs talk to the kernel, and how one kernel can speak Linux, FreeBSD and a language of its own.
6. **Storage**: disks, caches, file systems, and loading code into a running kernel.
7. **Networking**: how a message crosses a network, layer by layer, and a TCP/IP stack in one thread.
8. **Graphics**: from pixels to a text console, terminals, fonts and a compositor.
9. **Userland**: the service manager, logging in, the shell, the editor, and a compiler running inside the OS.
10. **funcbuild**: what a build system does, and the language that builds this one.
11. **Lessons**: what the library learned, and how you test a whole operating system.

Next: what happens in the first second after you press the power button.
