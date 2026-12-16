# How programs talk to the kernel

*Part 5 of **Building an operating system, explained**, a series on writing an x86-64 operating system from scratch in C++.*

Programs can't do much on their own. Part 1 explained why: they run in ring 3, where the processor refuses anything that touches devices or other programs' memory. To read a file, print a line, start another program or open a network connection, a program has to *ask the kernel*. That request is a **system call**, and the set of system calls a kernel offers, with their numbers, arguments and data layouts, is the kernel's most important interface. Every program ever compiled for it depends on those details, so they're very hard to change later.

This part explains how a system call works, from the instruction that crosses into the kernel to the result coming back. Then it covers two choices this kernel made that look contradictory: it speaks **Linux's** system call language exactly, so Linux programs run unchanged, and it also speaks **FreeBSD's** and one of **its own**, chosen per call.

## What happens during a system call

When a C program calls `read(fd, buffer, 100)`, the `read` function in the C library doesn't read anything. It puts a number identifying "read" and the three arguments in specific registers, and executes one instruction: `syscall`.

On x86-64 Linux, the convention is:

| Register | Holds |
|---|---|
| `rax` | the system call's number (`read` is 0, `write` is 1, `open` is 2...) |
| `rdi`, `rsi`, `rdx`, `r10`, `r8`, `r9` | up to six arguments |
| `rax`, on the way back | the result, or a negative error code |

The `syscall` instruction does three things at once: it switches the processor to ring 0, saves the program's position (the return address in `rcx`, the flags in `r11`), and jumps to the address the kernel stored in a special register (`LSTAR`) at boot. Interrupts are masked on the way in.

<figure class="diagram">
<svg viewBox="0 0 760 330" role="img" aria-label="A system call: the program sets registers and executes syscall; the kernel entry switches to the kernel stack, saves registers, dispatches to the handler, and returns with sysret">
<defs><marker id="m5a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<text x="20" y="24" class="small muted">ring 3: the program</text>
<rect x="10" y="36" width="260" height="60" rx="6" class="primary"/>
<text x="140" y="60" text-anchor="middle" class="small mono">rax = 0 (read)</text>
<text x="140" y="80" text-anchor="middle" class="small mono">rdi, rsi, rdx = fd, buf, 100</text>
<path d="M270,66 L296,66" class="line" marker-end="url(#m5a)"/>
<rect x="300" y="36" width="160" height="60" rx="6" class="primary"/>
<text x="380" y="72" text-anchor="middle" class="mono">syscall</text>
<rect x="520" y="36" width="220" height="60" rx="6" class="primary"/>
<text x="630" y="60" text-anchor="middle" class="small">continues with</text>
<text x="630" y="80" text-anchor="middle" class="small mono">rax = bytes, or -errno</text>
<line x1="20" y1="122" x2="740" y2="122" class="line dashed"/>
<text x="20" y="146" class="small muted">ring 0: the kernel</text>
<path d="M380,96 L380,156" class="line" marker-end="url(#m5a)"/>
<rect x="250" y="160" width="260" height="46" rx="6" class="accent"/>
<text x="380" y="182" text-anchor="middle" class="small">entry stub: switch to the thread's</text>
<text x="380" y="198" text-anchor="middle" class="small">kernel stack, save the registers</text>
<path d="M380,206 L380,232" class="line" marker-end="url(#m5a)"/>
<rect x="250" y="236" width="260" height="40" rx="6" class="accent"/>
<text x="380" y="261" text-anchor="middle" class="small">dispatch: number → handler</text>
<path d="M380,276 L380,296" class="line" marker-end="url(#m5a)"/>
<rect x="250" y="296" width="260" height="30" rx="6" class="box"/>
<text x="380" y="316" text-anchor="middle" class="small">the read handler does the work</text>
<path d="M510,311 C640,311 630,180 630,100" class="line" marker-end="url(#m5a)"/>
<text x="650" y="230" class="small">restore registers,</text>
<text x="650" y="248" class="small mono">sysretq</text>
</svg>
<figcaption>A system call is a controlled trip into ring 0 and back. The program's registers carry the request and the answer.</figcaption>
</figure>

### The first problem: which stack?

There's a detail the `syscall` instruction leaves to the kernel: **it doesn't change the stack**. The stack pointer still points into the program's memory, which the kernel can't trust (the program could have set it to anything). So the very first instructions of the kernel's entry code must find a kernel stack without using the stack at all:

```asm
# filename: kernel/arch/x86_64/syscall_entry.S
os_syscall_entry:
	swapgs                   /* gs now points at this CPU's kernel data */
	movq %rsp, %gs:0         /* park the user's rsp */
	movq %gs:8, %rsp         /* the running thread's kernel stack */
	pushq $0x1b              /* user ss */
	pushq %gs:0              /* user rsp */
	swapgs
	pushq %r11               /* user rflags (syscall put them there) */
	pushq $0x23              /* user cs */
	pushq %rcx               /* user rip (syscall put it there) */
	pushq %rax
	pushq %rdi
	/* ... every other general register ... */
	movq %rsp, %rbx
	andq $-16, %rsp
	movq %rbx, %rdi
	call os_syscall_dispatch
	/* ... pop everything back, then: */
	movq (%rsp), %rsp
	sysretq
```

The trick is `swapgs`. The `gs` segment register can point at a small per-processor data area, and `swapgs` swaps between the program's value and the kernel's. With the kernel's in place, `%gs:0` is a scratch slot and `%gs:8` holds the current thread's kernel stack (the scheduler updates it at every switch, as part 4 showed). So the entry code parks the user's stack pointer in the scratch slot, loads the kernel stack, and from there on it can push normally.

Then it pushes every register, which together form a structure the C++ code can read, the **syscall frame**. Its top five values are in exactly the order the `iretq` instruction (return from interrupt) expects. That matters because not every system call returns through `sysretq`: `execve` starts a brand-new program, `fork` creates a child that has never made a call, and returning from a signal handler restores a completely different set of registers. All of those leave through `iretq`, with register values the kernel chose.

The `andq $-16, %rsp` aligns the stack to 16 bytes, which the calling convention requires before calling a C++ function. And, as part 4 explained, the vector registers aren't saved at all: the kernel never touches them.

<div class="keypoints">

In short

- A program makes a system call by putting a number and arguments in registers and executing `syscall`.
- The processor switches to ring 0 but not to a new stack, so the entry code finds the thread's kernel stack through `gs`.
- All registers are saved in a frame that can also be left through `iretq`, for `execve`, `fork` and signals.

</div>

## Speaking Linux

What should the numbers mean? A kernel can invent its own system calls. This one mostly doesn't: it speaks **Linux's** language. Same numbers, same arguments, same structures in memory, same error codes.

The reason started out practical. ca's runtime was written for Linux first, so ca programs make Linux system calls. The easiest way to run them was to answer those calls. But once the kernel did, something more valuable followed: **any static Linux program runs**, ca or not.

### What "the same ABI" means

The word for this is **ABI**, for *application binary interface*: everything a compiled program relies on at the level of bytes and registers. An API says "there's a function `stat` that takes a path and fills a structure". An ABI says "call number 4, path pointer in `rdi`, and the structure has the file size at byte 48". Programs compiled for Linux have those numbers and offsets baked in, so a kernel that wants to run them must match them exactly.

<figure class="diagram">
<svg viewBox="0 0 760 230" role="img" aria-label="The same program file runs on Linux and on this kernel, because both answer the same system call numbers and layouts; results are compared">
<defs><marker id="m5b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="270" y="20" width="220" height="60" rx="6" class="primary"/>
<text x="380" y="46" text-anchor="middle">sharetest</text>
<text x="380" y="66" text-anchor="middle" class="small muted">one static Linux executable</text>
<path d="M320,80 L190,126" class="line" marker-end="url(#m5b)"/>
<path d="M440,80 L570,126" class="line" marker-end="url(#m5b)"/>
<rect x="60" y="130" width="250" height="56" rx="6" class="box"/>
<text x="185" y="154" text-anchor="middle">Linux, on my desktop</text>
<text x="185" y="174" text-anchor="middle" class="small muted">the reference</text>
<rect x="450" y="130" width="250" height="56" rx="6" class="accent"/>
<text x="575" y="154" text-anchor="middle">this kernel, in QEMU</text>
<text x="575" y="174" text-anchor="middle" class="small muted">the one being tested</text>
<text x="185" y="214" text-anchor="middle" class="small">52 checks pass</text>
<text x="575" y="214" text-anchor="middle" class="small">51 pass: the bug is mine</text>
</svg>
<figcaption>Same file, two kernels. Linux becomes an oracle for every test program.</figcaption>
</figure>

That's how most of the system was tested. A test program for, say, shared memory is built once, runs on my Linux desktop first, and has to give the same results in this kernel. When they differ, there's no debate about whether the test is right.

### Growing the subset one program at a time

Linux has over 300 system calls, and this kernel didn't implement them all up front. It grew one program at a time, guided by two habits:

- **Unimplemented calls return `ENOSYS`** ("function not implemented") and are logged once each. Running a new program shows exactly which calls it needs, in order, without a debugger. Programs are also used to probing with a call and falling back when they get `ENOSYS`.
- **Test programs run on Linux too**, as above.

Today the subset covers files (open, read, write, directories, links, `stat`, `mount`), memory (`mmap`, `mprotect`, `brk`...), processes (`fork`, `vfork`, `clone` with threads, `execve` including `#!` scripts and dynamically linked programs, `wait4`), signals, sessions and terminals, `futex` (the building block of user-space locks), `poll`/`select`, sockets, `eventfd`, `timerfd`, `memfd`, `getrandom`, and a long tail of information calls.

### Compatibility goes deeper than numbers: signals

**Signals** show how deep "the same ABI" goes. A signal is the kernel's way to notify a process asynchronously: `SIGINT` when you press Ctrl+C, `SIGCHLD` when a child exits, `SIGSEGV` on a bad memory access. A program can install a **handler**, a function to run when a signal arrives.

To run a handler, the kernel has to interrupt the program wherever it is, run the handler, and then resume the program exactly as it was. It does that by building a **signal frame** on the program's stack: a saved copy of every register (and the vector registers), plus information about the signal. Then it sets the program's instruction pointer to the handler. When the handler returns, it lands in a tiny piece of code (supplied by the C library) that makes the `rt_sigreturn` system call, which reads the frame back and restores everything.

<figure class="diagram">
<svg viewBox="0 0 760 210" role="img" aria-label="Signal delivery: program interrupted, kernel builds a signal frame on the user stack, handler runs, sigreturn restores the frame and the program resumes">
<defs><marker id="m5c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="10" y="40" width="150" height="56" rx="6" class="primary"/>
<text x="85" y="64" text-anchor="middle" class="small">program running</text>
<text x="85" y="82" text-anchor="middle" class="small muted">Ctrl+C pressed</text>
<path d="M160,68 L196,68" class="line" marker-end="url(#m5c)"/>
<rect x="200" y="40" width="170" height="56" rx="6" class="accent"/>
<text x="285" y="64" text-anchor="middle" class="small">kernel saves every</text>
<text x="285" y="82" text-anchor="middle" class="small">register in a frame</text>
<path d="M370,68 L406,68" class="line" marker-end="url(#m5c)"/>
<rect x="410" y="40" width="150" height="56" rx="6" class="primary"/>
<text x="485" y="64" text-anchor="middle" class="small">handler runs</text>
<text x="485" y="82" text-anchor="middle" class="small muted">in the program</text>
<path d="M560,68 L596,68" class="line" marker-end="url(#m5c)"/>
<rect x="600" y="40" width="150" height="56" rx="6" class="accent"/>
<text x="675" y="64" text-anchor="middle" class="small">rt_sigreturn:</text>
<text x="675" y="82" text-anchor="middle" class="small">frame restored</text>
<path d="M675,96 C675,160 85,160 85,114.5 L85,100" class="line dashed" marker-end="url(#m5c)"/>
<text x="380" y="190" text-anchor="middle" class="small muted">the program resumes at the exact instruction where it was interrupted</text>
</svg>
<figcaption>A signal handler runs in the middle of a program, then everything is put back.</figcaption>
</figure>

For C libraries to work, that frame has to be byte-for-byte Linux's layout. So this kernel builds Linux's exact x86-64 signal frame. It also fills in *who* sent the signal with Linux's codes, restarts interrupted system calls under Linux's rules, and passes programs the same startup information Linux does (the **auxiliary vector**: where the program's headers are, the user and group ids, whether it's running with elevated privileges). The musl C library reads those to decide, for instance, whether to trust environment variables.

All that groundwork paid off when the GCC compiler came to the OS (part 9): it only needed three more things from the kernel.

## A number is not just a number

Here's the twist. On Linux, the number in `rax` is an index into one flat table: 0 is `read`, 1 is `write`, and so on. In this kernel, the number has **structure**:

<figure class="diagram">
<svg viewBox="0 0 760 226" role="img" aria-label="Layout of the system call number: bits 0 to 11 index, 12 to 15 namespace, 16 to 18 flags, bit 30 reserved for Linux x32">
<text x="20" y="22" class="small muted">the value in rax, low bits on the right</text>
<rect x="20" y="36" width="170" height="50" rx="4" class="empty"/>
<text x="105" y="66" text-anchor="middle" class="small muted">unused</text>
<rect x="190" y="36" width="70" height="50" rx="4" class="box"/>
<text x="225" y="60" text-anchor="middle" class="small">bit 30</text>
<text x="225" y="76" text-anchor="middle" class="small muted">x32</text>
<rect x="260" y="36" width="100" height="50" rx="4" class="empty"/>
<rect x="360" y="36" width="120" height="50" rx="4" class="accent"/>
<text x="420" y="60" text-anchor="middle" class="small">bits 16-18</text>
<text x="420" y="76" text-anchor="middle" class="small">flags</text>
<rect x="480" y="36" width="110" height="50" rx="4" class="primary"/>
<text x="535" y="60" text-anchor="middle" class="small">bits 12-15</text>
<text x="535" y="76" text-anchor="middle" class="small">namespace</text>
<rect x="590" y="36" width="150" height="50" rx="4" class="box"/>
<text x="665" y="60" text-anchor="middle" class="small">bits 0-11</text>
<text x="665" y="76" text-anchor="middle" class="small">index</text>
<text x="20" y="118" class="small"><tspan class="title">index</tspan> (bits 0-11): which call within the namespace</text>
<text x="20" y="140" class="small"><tspan class="title">namespace</tspan> (bits 12-15): 0 = the process's own language; 1 Linux, 2 native, 3 FreeBSD</text>
<text x="20" y="162" class="small"><tspan class="title">flags</tspan> (bits 16-18): async, and two for the descriptor a call returns</text>
<text x="20" y="184" class="small"><tspan class="title">bit 30</tspan>: left alone, Linux uses it for its x32 variant</text>
<text x="20" y="214" class="small muted">a plain Linux number like 0 (read) has namespace 0 and no flags: it means read in the program's own language</text>
</svg>
<figcaption>The system call number, split into fields.</figcaption>
</figure>

The namespaces are four constants:

```cpp
# filename: abi/syscall.hpp
namespace call_space {
	inline constexpr ca::u64 own = 0U;
	inline constexpr ca::u64 linux_abi = 1U;
	inline constexpr ca::u64 native = 2U;
	inline constexpr ca::u64 freebsd = 3U;
} // namespace call_space
```

A stock Linux program knows nothing about any of this. It passes small numbers like `0` for `read`. Those have namespace 0, which means "whatever language this process speaks", and a Linux program speaks Linux. So plain numbers keep working. But any program can reach any namespace by naming it: a Linux program can make a native call, and a FreeBSD program can make a Linux one.

### Personalities

The language a process speaks is its **personality**. A personality is a table of function pointers that says how to *speak* that language:

- how to run each call;
- which calls can run asynchronously (below);
- how an interrupted call is restarted;
- and how a result goes back to the program. Linux returns `-errno` in `rax` (say, -2 for "no such file"). FreeBSD sets the processor's *carry flag* to mean "error" and returns a positive error number, with FreeBSD's own numbering.

Turning a number into "which personality, which call, which flags" is a few lines, run on every call:

```cpp
# filename: kernel/proc/personality.cpp
auto os::resolve_call(const ca::u64 own, const ca::u64 number) noexcept -> os::resolved_call {

	const ca::u64 flags = number & ~(os::CALL_INDEX_MASK | SPACE_MASK);
	if ((flags & ~FLAGS) != 0U || ((flags & ASYNC_ONLY) != 0U && (flags & os::call_flag::async) == 0U))
		return os::resolved_call{nullptr, 0U, 0U};
	const ca::u64 space = (number & SPACE_MASK) >> os::CALL_INDEX_BITS;
	return os::resolved_call{os::personality_of(space != os::call_space::own ? space : own), number & os::CALL_INDEX_MASK, flags};
}
```

It strips the index and namespace to keep the flags, rejects flags that mean nothing, picks the personality (the named one, or the process's own for namespace 0), and returns it with the index. Anything that doesn't resolve gets `ENOSYS`, which is exactly what programs check for.

A process starts with the Linux personality, its children inherit it through `fork`, and it only changes at `execve`, when a new program starts. It never changes under a running program, since its signal handlers and frames speak one language.

## Running FreeBSD programs

Namespace 3 is **FreeBSD 14**, another Unix-like system with a different ABI. When `execve` loads an ELF file marked as FreeBSD (the header has a byte for the operating system), the process gets the FreeBSD personality. The real, unmodified static programs from FreeBSD's `/rescue` directory (its emergency toolbox: `sh`, `ls`, `cp`, `tar`, `sed` and many more) run on this kernel.

Most FreeBSD system calls do the same work as a Linux call, with different numbers and different data layouts. So the FreeBSD namespace mostly **translates**:

<figure class="diagram">
<svg viewBox="0 0 760 230" role="img" aria-label="FreeBSD translation: FreeBSD call, arguments converted, Linux implementation runs, result converted back with carry flag and FreeBSD errno">
<defs><marker id="m5d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="10" y="40" width="160" height="70" rx="6" class="primary"/>
<text x="90" y="66" text-anchor="middle">FreeBSD's ls</text>
<text x="90" y="88" text-anchor="middle" class="small mono">fstat (its numbers)</text>
<path d="M170,75 L206,75" class="line" marker-end="url(#m5d)"/>
<rect x="210" y="40" width="160" height="70" rx="6" class="accent"/>
<text x="290" y="66" text-anchor="middle">translate in</text>
<text x="290" y="88" text-anchor="middle" class="small">copy of the registers</text>
<path d="M370,75 L406,75" class="line" marker-end="url(#m5d)"/>
<rect x="410" y="40" width="160" height="70" rx="6" class="box"/>
<text x="490" y="66" text-anchor="middle">Linux's fstat</text>
<text x="490" y="88" text-anchor="middle" class="small">the real work</text>
<path d="M570,75 L606,75" class="line" marker-end="url(#m5d)"/>
<rect x="610" y="40" width="140" height="70" rx="6" class="accent"/>
<text x="680" y="66" text-anchor="middle">translate out</text>
<text x="680" y="88" text-anchor="middle" class="small">FreeBSD's struct</text>
<path d="M680,110 C680,170 90,170 90,128.5 L90,114" class="line dashed" marker-end="url(#m5d)"/>
<text x="380" y="196" text-anchor="middle" class="small">result: carry flag set on error, FreeBSD's error numbers, FreeBSD's structure layout</text>
<text x="380" y="216" text-anchor="middle" class="small muted">structures pass through a scratch area of the program's memory to be converted</text>
</svg>
<figcaption>A FreeBSD call reuses the Linux implementation, with conversions on both sides.</figcaption>
</figure>

The translation works on a *copy* of the program's registers, because if the call is interrupted and restarted, it needs the originals. The list of differences is long and specific: error numbers; signal numbers and signal sets (the kernel keeps Linux's internally); FreeBSD's own signal frame and return path; its own startup stack; the layouts of `stat`, directory entries, terminal settings and wait statuses; the values of flags for `open`, `mmap` and `fcntl`. FreeBSD also has `sysctl`, a call to query system information by name, which here is a table of the 14 names `/rescue` actually asks for.

The test downloads FreeBSD 14.3's base system once (checking its SHA-256 hash), puts it on a disk, runs a small ABI test written for FreeBSD without a C library, then a script under FreeBSD's own `sh` that exercises the tools, and compares the output. Threads, file mappings, sockets and a few FreeBSD-specific features are still missing; the tools work around the `ENOSYS`.

## Any call, in the background

The flag bits allow something Linux doesn't have. Normally, a system call **blocks**: `read` on a slow pipe doesn't return until there's data. To do other things while waiting, a program needs threads, or "non-blocking" mode and an event loop.

In this kernel, setting the `async` flag on a call's number runs the call **on a kernel worker thread** and returns *immediately* with a new descriptor, which I call an **SD**. The program can carry on. When the call finishes, the SD becomes readable, and reading it gives the call's 8-byte result.

<figure class="diagram">
<svg viewBox="0 0 760 230" role="img" aria-label="Blocking versus asynchronous read: the blocking program waits; the asynchronous one gets a descriptor immediately and keeps working until the result is ready">
<text x="20" y="24" class="title">blocking read</text>
<rect x="20" y="36" width="80" height="28" rx="3" class="primary"/>
<text x="60" y="55" text-anchor="middle" class="small">read()</text>
<rect x="100" y="36" width="420" height="28" rx="3" class="empty"/>
<text x="310" y="55" text-anchor="middle" class="small muted">the program waits: nothing else happens</text>
<rect x="520" y="36" width="100" height="28" rx="3" class="primary"/>
<text x="570" y="55" text-anchor="middle" class="small">result</text>
<text x="20" y="114" class="title">asynchronous read</text>
<rect x="20" y="126" width="80" height="28" rx="3" class="primary"/>
<text x="60" y="145" text-anchor="middle" class="small">read|async</text>
<rect x="100" y="126" width="420" height="28" rx="3" class="primary"/>
<text x="310" y="145" text-anchor="middle" class="small">the program keeps working (print progress, ...)</text>
<rect x="520" y="126" width="100" height="28" rx="3" class="accent"/>
<text x="570" y="145" text-anchor="middle" class="small">read the SD</text>
<rect x="100" y="164" width="420" height="28" rx="3" class="box"/>
<text x="310" y="183" text-anchor="middle" class="small">a kernel worker runs the read</text>
<text x="100" y="216" class="small muted">an SD comes back at once; it becomes readable when the worker finishes</text>
</svg>
<figcaption>An asynchronous call returns a descriptor at once; the result comes later.</figcaption>
</figure>

It works for the calls where it makes sense: `read`, `write`, `open`, `pread`, `pwrite`, `fsync`, `nanosleep`, `wait4` and a few more. Inputs are copied when the call is submitted, and outputs are written when it completes. Closing the SD cancels the call.

To wait for many of them at once, there's a native call, `poll_calls`. It's `ppoll` (wait until any of these descriptors is ready) with one addition: each entry carries an address, and for every SD that's ready, the kernel writes the call's result there before returning. One system call waits for and collects many results. Here's a test program, `progress`, starting an asynchronous read of its input and waiting for it:

```cpp
# filename: user/tests/progress.cpp
static constexpr ca::u64 READ = 0U;
static constexpr ca::isz ASYNC_READ = READ | os::call_flag::async;
static constexpr ca::isz POLL_CALLS = os::call_number(os::call_space::native, os::native_number::poll_calls);

struct call_entry final {
		int _fd;
		short _events;
		short _reported;
		ca::u64 _result;
};

[[nodiscard]] static auto start_read(void) noexcept -> ca::result<ca::isz> {
	return ca::syscall::invoke(ASYNC_READ, 0, reinterpret_cast<ca::u64>(buffer), sizeof(buffer));
}

[[nodiscard]] static auto wait_call(const ca::isz sd, const ca::i64 nanoseconds, ca::i64& result) noexcept -> ca::result<ca::isz> {

	call_entry entry{static_cast<int>(sd), ca::sys::poll_events::readable, 0, reinterpret_cast<ca::u64>(&result)};
	const ca::i64 time[2] = {nanoseconds / 1000000000, nanoseconds % 1000000000};
	return ca::syscall::invoke(POLL_CALLS, &entry, 1, time, nullptr);
}
```

The asynchronous read is literally the read number with one more bit set. With `slowwrite | progress`, the program reads a slow pipe and reports how far it got every 200 ms, without threads and without non-blocking I/O.

The implementation is simple on purpose: one kernel thread per call, no pool of workers yet. It's a proof that the numbering scheme carries its weight more than a high-performance I/O system.

## The native namespace

Namespace 2 holds calls that don't exist in Linux or FreeBSD. Two of them shape the rest of the system.

### Scopes: a box processes can't leave

A service manager (part 9) needs to answer a simple question: "is this service still running?". On classic Unix, that's surprisingly hard. A service can `fork` a child and exit, the child can call `setsid` to start a new session, fork again... and the processes that make up the service are now scattered, unrelated in the process tree. (Linux answers this with *cgroups*, a hierarchy of process groups managed through a special file system.)

This kernel has a smaller answer: **scopes**. `scope_create` returns a descriptor for a new, empty set of processes. A process that calls `scope_enter` joins it, its children are born in it, and **nothing gets out**, not by `setsid`, not by forking twice.

<figure class="diagram">
<svg viewBox="0 0 760 230" role="img" aria-label="A scope contains a service's processes; forking, setsid and double forking all stay inside; the scope descriptor becomes readable when it is empty">
<defs><marker id="m5e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="160" y="20" width="440" height="170" rx="10" class="accent"/>
<text x="176" y="44" class="title">scope: web.service</text>
<rect x="190" y="64" width="120" height="44" rx="6" class="primary"/>
<text x="250" y="91" text-anchor="middle" class="small">daemon</text>
<path d="M310,86 L346,86" class="line" marker-end="url(#m5e)"/>
<rect x="350" y="64" width="110" height="44" rx="6" class="primary"/>
<text x="405" y="84" text-anchor="middle" class="small">child,</text>
<text x="405" y="100" text-anchor="middle" class="small">setsid()</text>
<path d="M460,86 L496,86" class="line" marker-end="url(#m5e)"/>
<rect x="500" y="64" width="84" height="44" rx="6" class="primary"/>
<text x="542" y="91" text-anchor="middle" class="small">fork again</text>
<text x="380" y="140" text-anchor="middle" class="small">every descendant is born inside the scope</text>
<text x="380" y="162" text-anchor="middle" class="small">and stays there</text>
<rect x="20" y="70" width="110" height="60" rx="6" class="box"/>
<text x="75" y="96" text-anchor="middle" class="small">service</text>
<text x="75" y="114" text-anchor="middle" class="small">manager</text>
<text x="380" y="216" text-anchor="middle" class="small muted">the manager holds the scope's descriptor: readable when the scope empties; scope_signal reaches every member</text>
</svg>
<figcaption>A scope: wherever a service's processes go in the process tree, they stay in its box.</figcaption>
</figure>

The scope's descriptor becomes readable once the scope has had members and is now empty, and `scope_signal` sends a signal to every member at once. The service manager puts each service in its own scope, so "is it still running?" has an exact answer, and stopping a service reaches every process it started.

### Channels: messages with rights attached

**Channels** are message pipes between processes, and they carry more than bytes. A message is:

- **bytes**: up to 64 KiB are copied; bigger messages (up to 64 MiB) *lend* their pages, mapped into the reader copy-on-write (part 3), so they're never copied at all;
- **open descriptors**, moved from the writer to the reader: the reader gets its own descriptor for the same open file, pipe or memory buffer;
- **the writer's credentials**, always attached: a server always knows exactly which user is asking.

`channel_call` sends a request and waits for the reply that answers it. A **service** is a listening channel registered at a path: `connect` creates a new channel and hands one end to the service. The path is only how you *find* the service; holding the channel's descriptor is what gives you the right to talk to it.

The compositor (part 8) is built on these: windows send their pictures to it as memory descriptors inside channel messages.

<div class="keypoints">

In short

- The kernel speaks Linux's ABI exactly, so static Linux programs run unchanged, and Linux can serve as a test oracle.
- Call numbers carry a namespace and flags: a process's own language by default, any other on request.
- FreeBSD programs run through a personality that translates their calls into Linux's.
- The async flag turns any suitable call into a background call that returns a descriptor.
- Native calls add scopes (a box processes can't leave) and channels (messages that carry descriptors and credentials).

</div>

## Process 1, and users

A few Linux behaviours had to be exactly right for the service manager, which runs as **process 1**, the first program the kernel starts. Process 1 adopts orphans (processes whose parent died) and collects their exit status. Signals it has no handler for are ignored, even `SIGKILL`, so it can't be killed by accident. The OOM killer (part 3) only picks it when there's nobody else. **Job control**, the machinery behind Ctrl+Z, `fg` and `bg` in a shell, follows Linux down to its corner cases.

Users and permissions are Linux's model too. Each process has user and group ids (real, effective and saved, which matter when a program runs with someone else's rights), supplementary groups, and *set-user-id* programs (like `passwd`, which runs as root whoever starts it, so it can update the password file). Every path lookup checks the owner and permissions of each directory on the way. There are no finer-grained capabilities: a process whose effective user id is 0 is root.

## What's left

No `signalfd`, no POSIX timers, no `epoll` (the scalable successor to `poll`), no `clone3`, and `kill` only targets processes, not individual threads. The FreeBSD call numbers and structures were written by hand, from FreeBSD's own list. Generating them belongs in ca, as a FreeBSD backend for the generator that already produces its Linux system call tables, which was always planned.

Next: disks, caches and file systems, and a kernel that loads its file system driver while it runs.
