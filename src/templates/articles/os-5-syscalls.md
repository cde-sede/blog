# One kernel, three system call languages

*Part 5 of a series on writing an x86-64 operating system from scratch in C++ on ca, my standard-library-free C++ library.*

A kernel's system call interface is the one design decision that's hard to take back: every program ever written for it depends on it. I made two choices that look contradictory. First, the kernel speaks **Linux**: same call numbers, same structures, same error codes, so a static Linux program runs unchanged. Second, it isn't *limited* to Linux: the call number carries a namespace, so the same kernel also speaks FreeBSD and a native language of its own, and any call can be made asynchronous with a flag.

This article explains both, starting from the instruction that crosses into the kernel.

## Ring 3 to ring 0

On x86-64, a program makes a system call with the `syscall` instruction: number in `rax`, arguments in `rdi`, `rsi`, `rdx`, `r10`, `r8`, `r9`. The CPU jumps to the address in the `LSTAR` register with interrupts masked, *without changing the stack*. The kernel's entry stub has to find its own stack before it can do anything:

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

The saved registers form an `os::arch::syscall_frame`. Its top five words (`ss`, `rsp`, `rflags`, `cs`, `rip`) are in the order `iretq` expects, the same as an interrupt frame. That matters because the way back isn't always `sysretq`: a new program image from `execve`, the child of a `fork` and a return from a signal handler all leave through `iretq` with a full register set that the kernel chose. The vector registers aren't saved at all, for the reason in the last article: the kernel never touches them.

## Speaking Linux

The Linux ABI isn't there for nostalgia. ca's freestanding runtime makes raw Linux system calls (it was written for Linux first), so the easiest way to run ca programs was to answer those calls. Once the kernel did, something more useful fell out: any **static Linux program** runs, ca or not. A test program built on my desktop runs in the OS without being rebuilt.

The subset grew one program at a time. Today it covers files (open, read, write, the `*at` family, `stat`/`statx`, `getdents64`, `fcntl`, `ioctl`, links, symlinks, `mount`), memory (`mmap` with private and shared mappings, `mremap`, `mprotect`, `madvise`, `brk`), processes (`fork`, `vfork`, `clone` with threads, `execve` with `#!` scripts and dynamic loaders, `wait4`, resource limits), signals (the whole `rt_sig*` family, alternate stacks, queued real-time signals), job control (sessions, process groups, controlling terminals), `futex`, `poll`/`select`, sockets, `eventfd`, `timerfd`, `memfd`, `getrandom` and a long tail of info calls.

Two practices made this manageable:

- **Unimplemented calls return `ENOSYS` and are logged once each.** Running a new program tells me exactly which calls it needs, in order, without a debugger.
- **The test programs run on Linux too.** `eventtest`, `sharetest`, `unixtest` and `ptytest` are static Linux binaries. I run them on the host first: Linux is the oracle. They pass there unchanged, and then they have to pass in my kernel.

Compatibility goes deeper than numbers. Signal handlers run on Linux's exact x86-64 signal frame (`rt_sigframe`: `ucontext`, `siginfo`, the `fxsave` area), so libc's `sigreturn` trampolines work. `siginfo` says who sent the signal with the same codes (`SI_USER`, `SI_QUEUE`, `CLD_*`...). Interrupted calls restart under the same rules as on Linux. The auxiliary vector has `AT_BASE`, `AT_PHDR`, `AT_ENTRY`, the user and group ids and `AT_SECURE`, because musl reads them to decide whether to trust the environment. When GCC arrived (part 9), it mostly needed `vfork`, `PT_INTERP` (a dynamic loader) and `membarrier`, because everything else was already there.

## A number is not just a number

Here's the twist. On Linux, the value in `rax` is an index into one flat table. In this kernel it has structure:

| Bits | Meaning |
|---|---|
| 0 - 11 | the call's index in its namespace |
| 12 - 15 | the namespace: 0 means "the process's personality" |
| 16 - 18 | per-call flags (`async`, and two for the descriptor it returns) |
| 30 | left alone: it's Linux's x32 bit |

The namespaces are:

```cpp
# filename: abi/syscall.hpp
namespace call_space {
	inline constexpr ca::u64 own = 0U;
	inline constexpr ca::u64 linux_abi = 1U;
	inline constexpr ca::u64 native = 2U;
	inline constexpr ca::u64 freebsd = 3U;
} // namespace call_space
```

A stock Linux program knows nothing about this. It passes small numbers like `0` for `read`, which have namespace 0, which means "whatever this process speaks", which for a Linux program is `linux_abi`. So plain numbers work. But any program can reach any namespace by naming it, whatever its personality: a Linux program can make a native call, and a FreeBSD program can make a Linux one.

Resolving a number is a few lines, run once per call:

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

A *personality* is a table of function pointers: how to make a call, which calls can run asynchronously, how interrupted calls restart, and how a result goes back to the caller (Linux returns `-errno` in `rax`; FreeBSD sets the carry flag and returns a positive errno). Anything that names no namespace, or sets a flag that means nothing for that call, gets `ENOSYS`, which is exactly what programs probe for.

A process's personality starts as Linux, is inherited by `fork`, and only changes at `execve`. It never changes under a running program, because its signal handlers and frames speak one ABI.

## Running FreeBSD's /rescue

Namespace 3 is **FreeBSD 14**. An ELF file branded FreeBSD (`EI_OSABI` 9) starts with that personality, and the real, unmodified static binaries from FreeBSD's `/rescue` run: `sh`, `ls`, `cp`, `tar`, `sed` and the rest.

Most FreeBSD calls do the same work as a Linux call with a different layout. So the FreeBSD namespace mostly *translates*: each call becomes the equivalent Linux call on a copy of the frame (a copy, because a restarted call needs the caller's original registers), and structures pass through a scratch area of user memory to be converted. The list of differences is long and specific:

- Errors in the carry flag, with FreeBSD's errno numbers.
- FreeBSD's signal numbers and signal sets, while the kernel keeps Linux's internally.
- Its own signal frame (`struct sigframe`), with a mapped page doing the work of FreeBSD's `sigcode` trampoline, and its own `sigreturn`.
- Its first stack and auxiliary vector.
- `stat`, `dirent`, `statfs`, `termios`, resource limits, wait statuses, `open`/`mmap`/`fcntl` flags and terminal ioctls, all with FreeBSD's layouts and values.
- `sysctl`: a table of the 14 names `/rescue` actually asks for, including the undocumented queries for a name's number and format.
- FreeBSD's libc changes the `FS` base itself with `wrfsbase`, so the kernel turns on `CR4.FSGSBASE` when the CPU offers it and reads `FS` back on every entry.

The test fetches FreeBSD 14.3's `base.txz` once (its SHA-256 checked), puts it on an ext2 disk, runs a small ABI test written for FreeBSD with no libc, then a script under FreeBSD's own `sh` that exercises the tools, and compares the output with what's expected. What's missing: threads (`thr_new`), file mappings (so no dynamic FreeBSD binaries), sockets, `kqueue`, jails and Capsicum. The tools accept `ENOSYS` for those.

## Any call, asynchronously

The flags field allows something Linux doesn't have. Setting `call_flag::async` on a call's number runs it on a kernel worker thread and returns *immediately* with a descriptor, which I call an **SD**. The SD becomes readable when the call finishes, and reading it gives the 8-byte result.

It works for the calls where it makes sense: `read`, `write`, `open`/`openat`, `pread`, `pwrite`, `fsync`, `fdatasync`, `copy_file_range`, `nanosleep` and `wait4`. Inputs are copied when the call is submitted and outputs land when it completes. Closing the last reference cancels the call and joins its worker.

There's also a native call, `poll_calls`, which is `ppoll` with a twist: each entry carries an address, and for every SD that's ready the kernel writes the call's result there before returning. One system call waits for and collects many results. Here's a test program, `progress`, starting an asynchronous read of standard input and waiting for it:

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

`slowwrite | progress` reads a slow pipe and reports how far it got every 200 ms, without threads and without non-blocking I/O.

The implementation is simple on purpose: one kernel thread per call, no pool yet. It's closer to a proof that the numbering scheme carries its weight than to io_uring.

## The native namespace

Namespace 2 holds the calls that don't exist anywhere else.

**Scopes** are what cgroups are for an init system, minus the hierarchy and the file system. `scope_create` returns a descriptor for a new, empty set of processes. A process that calls `scope_enter` joins it, its children are born in it, and nothing gets out: not `setsid`, not double-forking. The descriptor becomes readable once a scope that had members is empty, and `scope_signal` signals every member at once. The init system uses one per service, so "is this service still running?" has an exact answer even for daemons that fork.

**Channels** are message pipes. A message is bytes, plus open descriptors moved from the writer to the reader, plus the writer's credentials (always attached: a server always knows who's asking). Up to 64 KiB is copied. Bigger messages (up to 64 MiB, page-aligned) *lend* their pages copy-on-write, so the reader gets them mapped without a copy. `channel_call` sends a request and waits for the reply that answers it, with a timeout. A **service** is a listening channel bound to a path: `connect` makes a new channel and hands one end to the service. The descriptor is the right, the path only a way to get it. The compositor in part 8 is built on these.

There are also small native calls like `personality()` and `set_next_personality(space)`, which picks the namespace for the program the next `execve` starts.

## Process 1 and the rest

A few Linux behaviors had to be exact for the init system to work. Process 1 adopts orphans and reaps them. Signals it has no handler for are dropped when sent, even `SIGKILL`. The OOM killer only picks it when nobody else is left. Job control follows Linux down to the details: orphaned process groups aren't stopped by `SIGTSTP`, and a stopped one gets `SIGHUP` and `SIGCONT` when it becomes orphaned.

Credentials are Linux's too: real, effective and saved user and group ids, supplementary groups, set-user-id programs, sticky directories, and owner checks on every path walk. There are no capabilities: effective uid 0 is root.

## What's left

No `signalfd`, no POSIX timers (`timer_create`), no robust futexes, no `clone3`, no `CLONE_PIDFD`, no `epoll`. `kill` only takes process ids, not thread ids. The FreeBSD call numbers were read off FreeBSD's `syscalls.master` by a script and then written by hand. Generating them belongs in ca, as a FreeBSD backend for its system call generator, which was always planned.

Next time: disks, file systems, and a kernel that loads ext2 as a module.
