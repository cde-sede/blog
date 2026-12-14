# Threads, interrupts and the one millisecond bug

*Part 4 of a series on writing an x86-64 operating system from scratch in C++ on ca, my standard-library-free C++ library.*

With memory in place, the kernel can have more than one thing going on. This article covers how it gets interrupted, how it switches between threads, how it locks things, and a bug that hid in a five-line idle loop for a month and made every disk request cost a millisecond.

## Interrupts and time

The kernel installs its own GDT, TSS and IDT right at the start of `os_main`. The interrupt stubs are a little assembly that pushes a common frame and calls into C++, and they execute `clac` on the way in: with SMAP on, an interrupt that arrives while the kernel is legitimately copying user memory must not inherit that permission.

Faults get a proper report on the console and the serial port: the registers, the faulting address, and a backtrace that follows the frame-pointer chain (through kernel modules too, printed as `module+offset` so `addr2line` can find the line).

The old 8259 PICs are masked as soon as possible. Everything goes through the **local APIC**, whose timer ticks at 1000 Hz, and the **I/O APICs**, whose routing comes from ACPI's MADT table (by legacy IRQ, or by global system interrupt with trigger mode and polarity). The APIC timer's frequency isn't known in advance, so it's calibrated against the old PIT at boot, as is the TSC, which then serves as the clock.

Kernel timers are plain functions run from the tick at a deadline. They're kept in a list sorted by deadline, so the tick only looks at the head. `timerfd`, `setitimer`, `alarm` and `clock_nanosleep` are all built on them.

One more detail: every interrupt's timing is mixed into the kernel's random generator. It's ChaCha20 with fast key erasure, seeded from `RDSEED`/`RDRAND` and the TSC, and it backs `getrandom` and the `AT_RANDOM` bytes every program gets at start.

## Switching threads in six pushes

A context switch sounds like it should save every register. It doesn't need to. The switch is a function call, and the System V ABI already says which registers a function call may clobber. The caller has saved those it cares about. So the switch only has to preserve what a callee must preserve, `rbp`, `rbx` and `r12` to `r15`, then swap stacks:

```asm
# filename: kernel/arch/x86_64/context_switch.S
os_switch_context:
	pushq %rbp
	pushq %rbx
	pushq %r12
	pushq %r13
	pushq %r14
	pushq %r15
	movq %rsp, (%rdi)
	movq %rsi, %rsp
	popq %r15
	popq %r14
	popq %r13
	popq %r12
	popq %rbx
	popq %rbp
	ret
```

The `ret` at the end returns into whatever the *other* stack was doing when it switched away. For a thread that's never run, there's nothing to return into, so the scheduler fakes it: a new thread's stack is laid out as if it had called `os_switch_context` from `os_thread_start`, with its `os::thread` in `r12`. The first switch to it "returns" there:

```asm
# filename: kernel/arch/x86_64/context_switch.S
os_thread_start:
	movq %r12, %rdi
	xorl %ebp, %ebp          /* backtraces stop here */
	call os_thread_entry
	ud2
```

What about a thread preempted by the timer, in the middle of arbitrary code? Its interrupt stub has already pushed everything on its stack before the scheduler runs. The switch happens from inside the interrupt handler, so the six pushes are enough there too.

## The vector registers: never touched by the kernel

SSE and x87 state is 512 bytes per thread, and saving it on every interrupt is expensive. The kernel avoids the question entirely by never using those registers: it's compiled with `-mgeneral-regs-only`, ca included. ca's byte primitives (`copy_bytes` and friends) have integer-only versions for exactly this. So entering the kernel saves no vector register at all, and they still hold the interrupted program's values while the kernel runs.

Switching them is lazy. Each thread that has ever entered ring 3 owns a save area. The registers are "live" for one owner at a time, and switching to a user thread only saves and loads them if it's not already the owner. Kernel threads have no area, so switching to one leaves the registers alone. The common case (a user thread blocks on the disk, the idle thread runs, the user thread wakes up) costs nothing.

The test for this, `calltest vectors`, runs five processes that each fill `xmm0` to `xmm15`, `MXCSR` and the x87 control word with their own values, then switch back and forth and check nothing leaked. I made sure it fails if the lazy switch is broken on purpose. Pending x87 exceptions across switches can only be tested under KVM: QEMU's software emulation doesn't raise `#MF` the way real hardware does.

## The scheduler

Preemptive round robin: a 10-tick slice (10 ms), a ready queue (`ca::intrusive_list`), and wake-up preemption: a thread woken by an interrupt can take the CPU without waiting for the running one's slice to end. Here's the core:

```cpp
# filename: kernel/sched/thread.cpp
static auto schedule(void) noexcept -> void {

	os::thread* const previous = running;
	ca::optional<os::thread&> popped = ready.pop_front();
	os::thread* next = popped ? &*popped : nullptr;
	if (next == nullptr) {
		if (previous->_state == os::thread_state::running) {
			slice = os::TIMESLICE;
			return;
		}
		next = idle_thread;
	}
	if (previous->_state == os::thread_state::running && previous != idle_thread)
		make_ready(*previous);
	else if (previous == idle_thread)
		previous->_state = os::thread_state::ready;

	next->_state = os::thread_state::running;
	++next->_switches;
	slice = os::TIMESLICE;
	running = next;
	os::arch::set_thread_pointer(next->_thread_pointer);
	os::arch::set_kernel_entry_stack(next->_stack._top);
	const ca::u64 root = next->_page_root != 0U ? next->_page_root : os::kernel_space().root().value();
	if ((os::arch::read_cr3() & ~static_cast<ca::u64>(0xfffU)) != root)
		os::arch::write_cr3(root);
	os::arch::switch_fpu(next->_uses_fpu ? &next->_fpu : nullptr);
	os_switch_context(&previous->_saved_rsp, next->_saved_rsp);
	finish_switch();
}
```

Everything a thread switch changes is visible in those last lines: the TLS pointer (kernel threads have their own thread-local variables, and so does ca), the stack the CPU uses when ring 3 enters the kernel, the page table root (only reloaded when it changes, since kernel threads share the kernel's), and the FPU owner.

`finish_switch` handles one awkward problem: a thread can't free its own stack while it's still running on it. So a finished thread marks itself as *dying* and switches away, and whichever thread runs next frees it.

## Locks take the critical section as a lambda

Every lock in the kernel has the same interface: you pass the code that needs the lock.

```cpp
_lock.hold([&](void) noexcept -> void {
	/* the critical section */
});
```

Here's the spinlock in full:

```cpp
# filename: kernel/sync/spinlock.hpp
template <typename F>
auto hold(F&& f) noexcept -> decltype(f()) {
	const ca::u64 flags = os::arch::save_and_disable_interrupts();
	for (;;) {
		if (_held.exchange<ca::memory_order::acquire>(1U) == 0U)
			break;
		while (_held.load<ca::memory_order::relaxed>() != 0U)
			ca::spin_pause();
	}
	if constexpr (ca::is_void<decltype(f())>) {
		ca::forward<F>(f)();
		_held.store<ca::memory_order::release>(0U);
		os::arch::restore_interrupts(flags);
	} else {
		decltype(f()) value = ca::forward<F>(f)();
		_held.store<ca::memory_order::release>(0U);
		os::arch::restore_interrupts(flags);
		return value;
	}
}
```

`hold(f)` can't leave the lock taken: there's no `unlock` to forget, and no early `return` that skips it. The lambda's return value comes out of `hold`, so a critical section can compute something and hand it back. And since the kernel code is `noexcept` everywhere with no exceptions in the language mode, there's no unwinding path to worry about either.

The spinlock disables interrupts on the holding CPU. That's what lets an interrupt handler take the same lock as the code it interrupted without deadlocking. The sleeping **mutex** uses the same `hold(f)` interface but blocks instead of spinning, and `os::arch::without_interrupts(f)` is the bare form. On one CPU, turning interrupts off *is* the lock for scheduler state.

The mutex is a hand-off mutex: unlocking gives ownership directly to the first waiter, so a thread that just released the lock can't grab it straight back and starve the others.

```cpp
# filename: kernel/sync/mutex.cpp
auto os::mutex::lock(void) noexcept -> void {

	os::arch::without_interrupts([this](void) noexcept -> void {

		os::thread* const self = &os::current_thread();
		if (_owner == self) [[unlikely]]
			ca::trap("locking a mutex its owner already holds");
		if (_owner == nullptr) {
			_owner = self;
			return;
		}
		while (_owner != self)
			_waiters.wait();
	});
}

auto os::mutex::unlock(void) noexcept -> void {

	os::arch::without_interrupts([this](void) noexcept -> void {

		if (_owner != &os::current_thread()) [[unlikely]]
			ca::trap("unlocking a mutex held by another thread");
		_owner = _waiters.wake_one_thread();
	});
}
```

## Wait queues

Blocking in the kernel is built on `os::wait_queue`: mutexes, semaphores and `join` are made of it, and so are most other waits. Its one rule prevents the classic lost wake-up. The waiter checks its condition and calls `wait()` in the *same* interrupts-off section, in a loop:

```cpp
os::arch::without_interrupts([&](void) noexcept -> void {
	while (!condition())
		_queue.wait();
});
```

If the condition is false, the thread is on the queue before interrupts come back on, so a wake-up from an interrupt handler can't slip in between the check and the sleep. And the loop rechecks after every wake, because being woken only means "something changed", not "your condition is true".

For `poll` and `select`, one thread has to wait on many queues at once. That's a *watch*: a small link the thread puts on each queue it cares about, so a wake on any of them reaches it.

## The one millisecond bug

Here's the story I promised. On November 20th, I had just got GCC running inside the OS (that's part 9), and compiling a hello world took **6.6 seconds** under KVM. On the host it takes a few tens of milliseconds.

I timed each stage by reading `/proc/uptime` between them. Nearly all of it was reading `cc1` off the ext2 disk, at about 4 MB/s. The disk was a virtio device that answers in microseconds. So where did the time go?

The idle thread. It was essentially this:

```cpp
static auto idle(void*) noexcept -> void {
	for (;;)
		os::arch::wait_for_interrupt();   // sti; hlt
}
```

The kernel reads ext2 one block at a time. A read goes like this: the reading thread submits a request to the disk and blocks, the idle thread runs and halts, and the disk raises an interrupt when the data is there. The interrupt handler wakes the reader, putting it on the ready queue... and returns to the idle thread, which halts again. The reader only runs at the *next timer tick*, when the scheduler notices it. With a 1000 Hz tick, every disk request cost up to a millisecond of nothing, and one block per request meant 4 MB/s.

The fix is to have the idle thread look at the ready queue after every interrupt, with interrupts off so nothing can sneak in between the check and the `hlt`:

```cpp
# filename: kernel/sched/thread.cpp
static auto idle(void*) noexcept -> void {

	for (;;) {
		os::arch::disable_interrupts();
		if (!ready.empty())
			schedule();
		os::arch::wait_for_interrupt();
	}
}
```

The `sti; hlt` pair is the trick that makes the check safe: `sti` only takes effect after the *next* instruction, so an interrupt can't arrive between enabling interrupts and halting. If the queue was empty when checked, the CPU really is asleep before any interrupt can make it non-empty.

After the fix, ext2 reads went from 4 MB/s to about 140 MB/s, and the GCC compile from 6.6 seconds to 0.18. The same bug had been slowing down every disk read, every network packet and every keypress for a month, and nothing had been slow *enough* to notice until a compiler read tens of megabytes of binaries.

## What's left

One CPU. Everything above relies on it: scheduler state is guarded by turning interrupts off, the heap is pinned with interrupts off, and the run queue is global. SMP needs per-CPU run queues and locks, TLB shootdowns, per-CPU GDT, TSS and PAT setup, and `join` has to wait until the joined thread has really switched away. The code was written so that this stays possible (spinlocks are real spinlocks even though nothing contends them yet), but it's the largest piece of work left.

Next time: the system call layer, which speaks Linux, FreeBSD, and a language of its own.
