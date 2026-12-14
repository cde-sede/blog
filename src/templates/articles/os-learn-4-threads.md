# Interrupts, threads and locks

*Part 4 of **Building an operating system, explained**, a series on writing an x86-64 operating system from scratch in C++.*

A processor core does one thing at a time: it fetches an instruction, runs it, fetches the next one. Yet on any computer, dozens of programs seem to run at once, while the keyboard, the disk and the network all demand attention. This part is about the machinery that creates that illusion: **interrupts**, which let devices and the clock interrupt whatever is running; **threads** and the **scheduler**, which share the processor between many activities; and **locks**, which keep those activities from corrupting each other's data.

It ends with a bug that hid in the kernel's simplest function for a month, and made every disk read wait for nothing.

## Interrupts: the processor's doorbell

Imagine you're waiting for a package. You could walk to the door every ten seconds to check (that's **polling**), or you could do something else and let the doorbell tell you (that's an **interrupt**). Polling wastes your time when nothing happens, and still makes you late when something does.

Devices work the same way. When the disk finishes reading, when a key is pressed, when a network packet arrives, the device raises an **interrupt**: an electrical signal that makes the processor stop what it's doing, save just enough to come back later, and jump to a function the kernel registered for that kind of event, an **interrupt handler**. When the handler is done, the processor resumes exactly where it was, and the interrupted code never notices.

<figure class="diagram">
<svg viewBox="0 0 760 280" role="img" aria-label="Interrupt path: a device signals the I/O APIC, which sends a vector to the local APIC; the CPU looks the vector up in the IDT and runs the handler, then resumes">
<defs><marker id="m4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="10" y="30" width="130" height="60" rx="6" class="box"/>
<text x="75" y="56" text-anchor="middle">device</text>
<text x="75" y="76" text-anchor="middle" class="small muted">"data's ready"</text>
<path d="M140,60 L176,60" class="line" marker-end="url(#m4a)"/>
<rect x="180" y="30" width="130" height="60" rx="6" class="primary"/>
<text x="245" y="56" text-anchor="middle">I/O APIC</text>
<text x="245" y="76" text-anchor="middle" class="small muted">routes the line</text>
<path d="M310,60 L346,60" class="line" marker-end="url(#m4a)"/>
<rect x="350" y="30" width="130" height="60" rx="6" class="primary"/>
<text x="415" y="56" text-anchor="middle">local APIC</text>
<text x="415" y="76" text-anchor="middle" class="small muted">next to the CPU</text>
<path d="M480,60 L516,60" class="line" marker-end="url(#m4a)"/>
<rect x="520" y="30" width="230" height="60" rx="6" class="accent"/>
<text x="635" y="56" text-anchor="middle">CPU: stop, save,</text>
<text x="635" y="76" text-anchor="middle">look the vector up in the IDT</text>
<path d="M635,90 L635,126" class="line" marker-end="url(#m4a)"/>
<rect x="520" y="130" width="230" height="60" rx="6" class="box"/>
<text x="635" y="156" text-anchor="middle">interrupt handler</text>
<text x="635" y="176" text-anchor="middle" class="small muted">kernel code, ring 0</text>
<path d="M520,160 L246,160" class="line" marker-end="url(#m4a)"/>
<text x="380" y="150" text-anchor="middle" class="small">return: restore, resume</text>
<rect x="10" y="130" width="230" height="60" rx="6" class="box"/>
<text x="125" y="156" text-anchor="middle">the interrupted code</text>
<text x="125" y="176" text-anchor="middle" class="small muted">continues, none the wiser</text>
<text x="380" y="238" text-anchor="middle" class="small muted">the IDT (interrupt descriptor table) maps each of 256 vectors to a handler;</text>
<text x="380" y="258" text-anchor="middle" class="small muted">the same mechanism handles faults (page fault = vector 14) and the timer</text>
</svg>
<figcaption>From a device's signal to the kernel's handler and back.</figcaption>
</figure>

The processor finds the handler through the **IDT** (interrupt descriptor table), a table the kernel fills with 256 entries, one per *vector* number. Some vectors are the processor's own exceptions: division by zero is 0, a page fault is 14. The rest are for devices.

### Who routes the signals

Between the devices and the processor sits an **interrupt controller**. The original PC had two chips called **PICs** (8259), with 15 lines between them. Modern machines use **APICs** ("advanced" PICs): one **local APIC** next to each processor core, and one or more **I/O APICs** that collect the devices' lines and forward them as vectors. The kernel masks the old PICs as soon as it starts, and programs the I/O APICs from a table the firmware provides (ACPI's MADT), which says which legacy line ended up on which input, and how each line signals.

### The heartbeat: the timer

One interrupt matters more than all the others: the **timer**. The local APIC has a timer that the kernel programs to fire 1000 times a second. Every tick, the kernel gets control back, whatever was running. Without it, a program stuck in an infinite loop would keep the processor forever.

The APIC timer's speed isn't known in advance (it depends on the machine), so at boot the kernel measures it against an old, slow but precisely known timer chip, the **PIT**. It does the same for the **TSC**, a counter inside the processor that increases at a fixed rate, which then serves as the kernel's clock.

The kernel's own timers ("run this function in 5 seconds") are kept in a list sorted by deadline, so each tick only has to look at the first one. Program-facing timers (`sleep`, `alarm`, `timerfd`) are built on them.

### Small things done on every interrupt

Two details about the interrupt entry code:

- **Fault reports.** When something goes wrong in the kernel, the fault handler prints the registers, the faulting address, and a **backtrace**: the chain of function calls that led there, found by following the saved frame pointers on the stack. Addresses in kernel modules are printed as `module+offset`, so a debugging tool can find the source line.
- **Randomness.** The exact timing of every interrupt is a little unpredictable (when you press a key, when a disk answers), so it's mixed into the kernel's random number generator, a ChaCha20 generator also seeded from the processor's own random instructions. It feeds `getrandom` and the random bytes every program receives when it starts.

<div class="keypoints">

In short

- Devices signal the processor with interrupts; the processor runs the handler the IDT names, then resumes.
- The APICs route devices' signals to vectors; the old PICs are switched off.
- A timer interrupt 1000 times a second guarantees the kernel always gets control back.

</div>

## Threads: many activities, one processor

A **thread** is one sequence of execution: a position in the code (the instruction pointer), the values in the processor's registers, and a **stack** for its function calls and local variables. A **process** is a running program: an address space (part 3) plus one or more threads running in it. The kernel also has threads of its own, which do background work like writing the disk cache back.

To run many threads on one processor, the kernel takes turns: run thread A for a while, then **switch** to B, then C, then A again. A switch must save everything A needs to continue later, and restore what B had when it stopped. That's a **context switch**.

### Switching threads in six pushes

What does a thread's "context" contain? You might expect all sixteen general registers, the flags, the vector registers... but the kernel can save far less, thanks to an agreement every compiler already follows: the **calling convention**.

When a function calls another, the convention (on x86-64 Linux, the "System V ABI") divides the registers in two groups:

| Group | Registers | Rule |
|---|---|---|
| **caller-saved** | `rax`, `rcx`, `rdx`, `rsi`, `rdi`, `r8` to `r11` | the called function may destroy them; a caller that needs them saves them first |
| **callee-saved** | `rbx`, `rbp`, `r12` to `r15` (and the stack pointer) | the called function must give them back unchanged |

Now the trick: the context switch is written as **an ordinary function**, `os_switch_context`. Whoever calls it has already saved the caller-saved registers it cares about, because that's what code does around any call. So the switch only has to preserve the six callee-saved registers, then swap stacks:

```asm
# filename: kernel/arch/x86_64/context_switch.S
os_switch_context:            /* rdi: where to save the old stack pointer, rsi: the new one */
	pushq %rbp
	pushq %rbx
	pushq %r12
	pushq %r13
	pushq %r14
	pushq %r15
	movq %rsp, (%rdi)         /* remember where the old thread's stack is */
	movq %rsi, %rsp           /* from here on, we're on the new thread's stack */
	popq %r15
	popq %r14
	popq %r13
	popq %r12
	popq %rbx
	popq %rbp
	ret
```

<figure class="diagram">
<svg viewBox="0 0 760 300" role="img" aria-label="Context switch: thread A pushes six registers on its stack and saves its stack pointer; the CPU loads thread B's stack pointer, pops B's six registers and returns into B">
<text x="130" y="22" text-anchor="middle" class="title">thread A's stack</text>
<text x="560" y="22" text-anchor="middle" class="title">thread B's stack</text>
<rect x="40" y="36" width="180" height="30" rx="3" class="box"/><text x="130" y="56" text-anchor="middle" class="small">A's earlier frames</text>
<rect x="40" y="68" width="180" height="30" rx="3" class="box"/><text x="130" y="88" text-anchor="middle" class="small">return address</text>
<rect x="40" y="100" width="180" height="120" rx="3" class="primary"/>
<text x="130" y="134" text-anchor="middle" class="small">rbp, rbx,</text>
<text x="130" y="154" text-anchor="middle" class="small">r12, r13, r14, r15</text>
<text x="130" y="180" text-anchor="middle" class="small muted">pushed just now</text>
<text x="235" y="214" class="small mono">← saved rsp</text>
<rect x="470" y="36" width="180" height="30" rx="3" class="box"/><text x="560" y="56" text-anchor="middle" class="small">B's earlier frames</text>
<rect x="470" y="68" width="180" height="30" rx="3" class="box"/><text x="560" y="88" text-anchor="middle" class="small">return address</text>
<rect x="470" y="100" width="180" height="120" rx="3" class="accent"/>
<text x="560" y="134" text-anchor="middle" class="small">rbp, rbx,</text>
<text x="560" y="154" text-anchor="middle" class="small">r12, r13, r14, r15</text>
<text x="560" y="180" text-anchor="middle" class="small muted">pushed when B</text>
<text x="560" y="198" text-anchor="middle" class="small muted">switched away</text>
<text x="665" y="214" class="small mono">← rsp now</text>
<text x="380" y="256" text-anchor="middle" class="small">pops restore B's six registers, and ret returns to the</text>
<text x="380" y="276" text-anchor="middle" class="small">instruction after B's own call to os_switch_context</text>
</svg>
<figcaption>Each thread's registers wait on its own stack. Switching is changing which stack the processor uses.</figcaption>
</figure>

The `ret` at the end is the clever part. It pops a return address from the *new* stack, so it returns into whatever B was doing when B itself called `os_switch_context`, long ago. From B's point of view, its call to the switch function simply returned.

A brand-new thread never called the switch function, so there's nothing to return into. The scheduler fakes it: it prepares the new thread's stack *as if* it had called `os_switch_context` from a small function, `os_thread_start`, with the thread's descriptor in `r12`. The first switch to it "returns" there, and that function calls the thread's real entry point:

```asm
# filename: kernel/arch/x86_64/context_switch.S
os_thread_start:
	movq %r12, %rdi          /* the thread, as the first argument */
	xorl %ebp, %ebp          /* backtraces stop here */
	call os_thread_entry
	ud2                      /* never reached */
```

What about a thread interrupted by the timer, in the middle of arbitrary code, with every register in use? Then the interrupt entry code has already pushed *all* the registers on that thread's stack before calling the scheduler. The switch happens from inside the handler, and when the thread is resumed, the handler finishes by restoring them all. The six pushes are enough there too.

### The registers the kernel never touches

There's another set of registers: the **vector registers** (SSE and x87, used for floating point and for processing many bytes at once). Saving and restoring them takes 512 bytes per thread, which is costly to do on every interrupt.

This kernel avoids the question entirely: it never uses them. It's compiled with a flag, `-mgeneral-regs-only`, that forbids the compiler from generating any instruction that touches them, in the kernel and in the copy of ca the kernel uses. ca's byte-copying and searching functions have integer-only versions for exactly this case. So entering the kernel saves no vector register at all, and they keep the interrupted program's values the whole time.

They still have to be switched between *programs*, and that's done lazily. The registers belong to one thread at a time (the "owner"). Switching to a program's thread only saves and loads them if that thread isn't already the owner, and switching to a kernel thread leaves them alone. The most common pattern (a program waits for the disk, the idle thread runs, the same program wakes up) then costs nothing at all.

The test for this runs five processes that each fill all the vector registers with their own values, switch back and forth, and check that nothing leaked from one to another. To trust the test, I broke the lazy switch on purpose and checked that the test caught it.

## The scheduler

The **scheduler** decides which thread runs next. This one uses **preemptive round robin**, the simplest fair design:

- Threads that are ready to run wait in a queue, the **ready queue** (a `ca::intrusive_list`).
- The running thread gets a **time slice** of 10 ticks, 10 ms. When it runs out, the thread goes to the back of the queue and the next one runs. "Preemptive" means the thread doesn't get a say: the timer takes the processor away.
- A thread that **blocks** (waits for the disk, the keyboard, a lock) leaves the processor immediately and isn't in the queue until something wakes it.
- **Wake-up preemption**: a thread woken by an interrupt (say, its disk read finished) can take the processor right away, without waiting for the running thread's slice to end.

<figure class="diagram">
<svg viewBox="0 0 760 210" role="img" aria-label="Timeline of round robin scheduling with three threads, a blocking wait and an interrupt wake-up">
<line x1="60" y1="150" x2="740" y2="150" class="grid"/>
<text x="10" y="60" class="small">A</text>
<text x="10" y="95" class="small">B</text>
<text x="10" y="130" class="small">C</text>
<rect x="60" y="44" width="100" height="24" rx="3" class="primary"/>
<rect x="160" y="79" width="100" height="24" rx="3" class="primary"/>
<rect x="260" y="114" width="40" height="24" rx="3" class="primary"/>
<rect x="300" y="44" width="100" height="24" rx="3" class="primary"/>
<rect x="400" y="79" width="60" height="24" rx="3" class="primary"/>
<rect x="460" y="114" width="50" height="24" rx="3" class="accent"/>
<rect x="510" y="79" width="40" height="24" rx="3" class="primary"/>
<rect x="550" y="44" width="100" height="24" rx="3" class="primary"/>
<rect x="650" y="79" width="90" height="24" rx="3" class="primary"/>
<line x1="300" y1="114" x2="460" y2="114" class="line dashed"/>
<text x="304" y="174" class="small">C blocks on the disk</text>
<text x="456" y="194" class="small">the disk's interrupt wakes C: it runs at once</text>
<text x="60" y="174" class="small muted">10 ms slices</text>
<text x="60" y="30" class="small muted">time →</text>
</svg>
<figcaption>Round robin: each thread gets 10 ms in turn. C blocks waiting for the disk, and takes the processor back as soon as the disk answers.</figcaption>
</figure>

Here's the heart of it:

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

Reading it top to bottom: take the first ready thread. If there's none, the current thread keeps running if it can, and otherwise the **idle thread** runs (the thread that runs when there's nothing to do; we'll meet it again). The previous thread goes to the back of the queue if it was still running. Then everything that changes with a thread is changed:

- the **thread pointer**, which locates the thread's thread-local variables (ca uses some, even in the kernel);
- the **kernel entry stack**: when this thread's program makes a system call, the processor needs to know which kernel stack to switch to;
- the **page table root**, `CR3`, if the new thread belongs to a different process. Reloading it flushes the TLB (part 3), so it's only done when it actually changes;
- the **vector registers'** owner, lazily, as above;
- and finally the stacks themselves, with `os_switch_context`.

`finish_switch` deals with a small puzzle: a thread that has finished can't free its own stack, since it's still running on it. So a finished thread marks itself as *dying* and switches away, and the next thread to run frees what it left behind.

<div class="keypoints">

In short

- A thread is registers plus a stack; a context switch saves one set and loads another.
- Because the switch is a normal function call, it only saves the six registers a function must preserve.
- The kernel never uses vector registers, so it never saves them on entry, and switches them lazily between programs.
- The scheduler gives each ready thread 10 ms in turn, and lets a thread woken by an interrupt run at once.

</div>

## Why locks exist

With interrupts and switches, two activities can now touch the same data at the "same" time. On one processor they don't literally run simultaneously, but one can be stopped at any instruction, and the other run in between. That's enough to cause trouble.

Take the simplest possible operation: `counter = counter + 1`. To the processor, that's three steps: load the value into a register, add one, store it back. If two threads do it and one is interrupted at the wrong moment:

<figure class="diagram">
<svg viewBox="0 0 760 260" role="img" aria-label="Race condition: two threads both load 5, both add one, both store 6; one increment is lost">
<text x="150" y="24" text-anchor="middle" class="title">thread A</text>
<text x="380" y="24" text-anchor="middle" class="title">counter in memory</text>
<text x="610" y="24" text-anchor="middle" class="title">thread B</text>
<rect x="60" y="40" width="180" height="32" rx="4" class="primary"/><text x="150" y="61" text-anchor="middle" class="small">load: register = 5</text>
<text x="380" y="61" text-anchor="middle" class="mono">5</text>
<text x="380" y="98" text-anchor="middle" class="small muted">timer: switch to B</text>
<rect x="520" y="112" width="180" height="32" rx="4" class="accent"/><text x="610" y="133" text-anchor="middle" class="small">load: register = 5</text>
<rect x="520" y="148" width="180" height="32" rx="4" class="accent"/><text x="610" y="169" text-anchor="middle" class="small">add, store 6</text>
<text x="380" y="169" text-anchor="middle" class="mono">6</text>
<text x="380" y="198" text-anchor="middle" class="small muted">switch back to A</text>
<rect x="60" y="210" width="180" height="32" rx="4" class="primary"/><text x="150" y="231" text-anchor="middle" class="small">add, store 6</text>
<text x="380" y="231" text-anchor="middle" class="mono">6, not 7</text>
</svg>
<figcaption>A race condition: two increments, one lost. A had already read the old value when B changed it.</figcaption>
</figure>

This is a **race condition**: the result depends on the exact timing. Races are among the nastiest bugs there are, because they happen rarely, and never when you're watching. The cure is to make the three steps a **critical section**: a piece of code that, once started, no one else can enter until it's done. A **lock** is what guards a critical section.

### On one processor: interrupts off

On a single processor, there's a blunt and effective lock: **turn interrupts off**. Without interrupts, there's no timer tick, so no switch, and no handler running in the middle. The code runs from start to end undisturbed. This kernel protects its scheduler state exactly that way, which is only correct because there's one processor: on a machine with several, another core could run the same code at the same moment, interrupts or not.

### Locks take the critical section as a function

Every lock in this kernel has the same, slightly unusual interface. You don't call `lock()` and later `unlock()`. You hand the lock the code to run while it's held, as a lambda (an anonymous function):

```cpp
_lock.hold([&](void) noexcept -> void {
	/* the critical section */
});
```

Here's the spinlock, in full:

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

How it works:

1. Turn interrupts off on this processor (remembering whether they were on).
2. **Spin**: atomically swap a 1 into the `_held` flag. If the old value was 0, the lock was free and is now ours. If it was 1, someone else has it: wait, reading the flag until it drops to 0, then try again. (`spin_pause` tells the processor we're in a waiting loop, which saves power.) "Atomically" means the swap happens as one indivisible step, even with several processors, so two of them can't both see 0.
3. Run the critical section, `f`.
4. Release: store 0 in the flag, and restore interrupts.

The memory orders (`acquire`, `release`) are instructions to the compiler and the processor about reordering: nothing inside the critical section may be moved before the lock is taken or after it's released.

Why the lambda style? Because `hold(f)` **can't leave the lock taken**. With separate `lock()` and `unlock()` calls, an early `return` in the middle, or a forgotten `unlock` on one path, leaves the lock held forever, and the next thread that wants it waits forever. Here there's no `unlock` to forget. And since the lambda's return value comes out of `hold`, a critical section can compute something and hand it back.

The spinlock turns interrupts off for a reason: if an interrupt handler wanted a lock already held by the code it interrupted, it would spin forever, because the holder can't run until the handler returns. With interrupts off while a spinlock is held, that can't happen.

### Mutexes: sleeping instead of spinning

Spinning is fine for very short sections. For longer ones (say, a file system operation that waits for the disk), a waiting thread should **sleep** and let others run. That's a **mutex** (for "mutual exclusion"). It uses the same `hold(f)` interface, but a thread that finds it taken goes to sleep in a queue.

This one is a **hand-off** mutex: when the owner unlocks, ownership goes *directly* to the first waiting thread. Otherwise, a thread that releases the lock and immediately wants it again could grab it straight back, again and again, while the others never get a turn.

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

Notice the two `ca::trap`s: locking a mutex you already hold (which would wait for yourself forever) and unlocking someone else's mutex are bugs, so they stop the kernel on the spot with a reason, instead of becoming a mysterious hang later.

## Waiting without missing the wake-up

How does a thread "go to sleep until something happens"? Through a **wait queue**: a list of threads waiting for some condition. Mutexes are built on one, and so are most waits in the kernel ("until the disk finishes", "until a pipe has data").

There's a classic trap here, the **lost wake-up**:

<figure class="diagram">
<svg viewBox="0 0 760 230" role="img" aria-label="Lost wake-up: the waiter checks the condition, an interrupt makes it true and wakes nobody, then the waiter sleeps forever">
<text x="160" y="24" text-anchor="middle" class="title">waiting thread</text>
<text x="560" y="24" text-anchor="middle" class="title">interrupt handler</text>
<rect x="60" y="40" width="200" height="34" rx="4" class="primary"/><text x="160" y="62" text-anchor="middle" class="small">"is there data?" no</text>
<rect x="460" y="90" width="200" height="34" rx="4" class="accent"/><text x="560" y="112" text-anchor="middle" class="small">data arrives</text>
<rect x="460" y="128" width="200" height="34" rx="4" class="accent"/><text x="560" y="150" text-anchor="middle" class="small">wake the queue: empty</text>
<rect x="60" y="178" width="200" height="34" rx="4" class="primary"/><text x="160" y="200" text-anchor="middle" class="small">go to sleep on the queue</text>
<text x="290" y="200" class="small muted">... forever: the wake-up already happened</text>
</svg>
<figcaption>If the check and the sleep can be separated by an interrupt, the wake-up can fall in between and be lost.</figcaption>
</figure>

The rule that prevents it: the waiter checks its condition and puts itself on the queue **in the same interrupts-off section**, in a loop:

```cpp
os::arch::without_interrupts([&](void) noexcept -> void {
	while (!condition())
		_queue.wait();
});
```

If the condition is false, the thread is on the queue before interrupts come back on, so a wake-up can't slip in between the check and the sleep. (Inside `wait`, the thread marks itself blocked, joins the queue and switches away, all with interrupts still off.) And the `while` loop re-checks after every wake-up, because being woken only means "something changed", not "your condition is now true": another thread may have taken the data first.

For `poll` and `select`, where one thread waits on many things at once (any of ten network connections, say), a thread puts a small link called a *watch* on each queue it cares about, so a wake-up on any of them reaches it.

<div class="keypoints">

In short

- A race condition happens when code can be interrupted between reading and writing shared data.
- On one processor, turning interrupts off makes a critical section safe.
- Locks here take the critical section as a lambda, so they can never be left held by mistake.
- Spinlocks wait actively, mutexes sleep and hand ownership straight to the next waiter.
- Waiters check their condition and join the queue with interrupts off, in a loop, so no wake-up is lost.

</div>

## The one millisecond bug

Now the story. On November 20th, I had just got the GCC compiler running inside the OS (part 9), and compiling a "hello world" took **6.6 seconds**, inside a virtual machine with hardware acceleration. On the host, the same compile takes a few tens of milliseconds.

I timed each stage of the compiler, by reading the uptime between them. Nearly all the time was spent reading the compiler's own executable files from the disk, at about 4 MB/s. The disk was a virtual device that answers in microseconds. So where did the time go?

The answer was in the **idle thread**, the thread that runs when no other thread is ready. Its job is to put the processor to sleep until something happens. It was essentially this:

```cpp
static auto idle(void*) noexcept -> void {
	for (;;)
		os::arch::wait_for_interrupt();   // sti; hlt: enable interrupts, sleep until one arrives
}
```

Now follow one disk read. The file system reads one block at a time, and each block goes like this:

<figure class="diagram">
<svg viewBox="0 0 760 300" role="img" aria-label="Timeline of the bug: after the disk interrupt wakes the reader, the idle thread halts again and the reader waits for the next timer tick; after the fix it runs at once">
<text x="20" y="24" class="title">before the fix</text>
<line x1="60" y1="110" x2="740" y2="110" class="grid"/>
<text x="10" y="66" class="small">reader</text>
<text x="10" y="98" class="small">idle</text>
<rect x="60" y="50" width="40" height="22" rx="3" class="primary"/>
<rect x="100" y="82" width="20" height="22" rx="3" class="box"/>
<line x1="120" y1="40" x2="120" y2="110" class="line accent-line"/>
<text x="124" y="40" class="small">disk interrupt: reader is ready</text>
<rect x="124" y="82" width="526" height="22" rx="3" class="box"/>
<text x="380" y="98" text-anchor="middle" class="small muted">idle halts again: nobody looks at the ready queue</text>
<line x1="650" y1="40" x2="650" y2="110" class="line accent-line"/>
<text x="646" y="40" text-anchor="end" class="small">next timer tick</text>
<rect x="650" y="50" width="40" height="22" rx="3" class="primary"/>
<text x="385" y="132" text-anchor="middle" class="small muted">up to 1 ms of nothing, for every block read</text>
<text x="20" y="180" class="title">after the fix</text>
<line x1="60" y1="266" x2="740" y2="266" class="grid"/>
<text x="10" y="222" class="small">reader</text>
<text x="10" y="254" class="small">idle</text>
<rect x="60" y="206" width="40" height="22" rx="3" class="primary"/>
<rect x="100" y="238" width="20" height="22" rx="3" class="box"/>
<line x1="120" y1="196" x2="120" y2="266" class="line accent-line"/>
<text x="124" y="196" class="small">disk interrupt</text>
<rect x="124" y="206" width="40" height="22" rx="3" class="primary"/>
<rect x="164" y="238" width="20" height="22" rx="3" class="box"/>
<line x1="184" y1="196" x2="184" y2="266" class="line accent-line"/>
<rect x="188" y="206" width="40" height="22" rx="3" class="primary"/>
<rect x="228" y="238" width="20" height="22" rx="3" class="box"/>
<line x1="248" y1="196" x2="248" y2="266" class="line accent-line"/>
<rect x="252" y="206" width="40" height="22" rx="3" class="primary"/>
<text x="310" y="226" class="small">idle checks the queue after each interrupt:</text>
<text x="310" y="246" class="small">the reader runs at once, block after block</text>
<text x="385" y="290" text-anchor="middle" class="small muted">(not to scale: the disk answers in microseconds)</text>
</svg>
<figcaption>The same read, before and after. The wasted time was the gap between the disk's answer and the next timer tick.</figcaption>
</figure>

1. The reading thread asks the disk for a block and blocks.
2. Nothing else is ready, so the idle thread runs and halts the processor.
3. Microseconds later, the disk raises its interrupt. The handler wakes the reader, which puts it on the ready queue...
4. ...and returns to the idle thread, which halts again. Nobody looked at the ready queue.
5. The reader only runs at the **next timer tick**, when the scheduler notices it. With a tick every millisecond, that's up to a millisecond of nothing, per block.

One block per request and up to a millisecond per request: 4 MB/s. The fix is to make the idle thread check the ready queue after every interrupt, with interrupts off so that nothing can sneak in between the check and the halt:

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

There's a subtle point in that last line, the same lost wake-up problem as above. Between "the queue is empty" and "halt", an interrupt could make the queue non-empty, and the processor would then halt with a thread ready. The `sti; hlt` pair inside `wait_for_interrupt` closes that gap through a guarantee of the processor: `sti` (enable interrupts) only takes effect *after the next instruction*. So no interrupt can arrive between `sti` and `hlt`: if one is pending, it's delivered while halted, and wakes the processor right back up. If the queue was empty when checked, the processor is really asleep before anything can fill it.

The results:

<figure class="diagram">
<svg viewBox="0 0 760 200" role="img" aria-label="Before and after the fix: disk reads from 4 to 140 megabytes per second; compiling hello world from 6.6 to 0.18 seconds">
<text x="20" y="22" class="title">reading ext2 files (MB/s, higher is better)</text>
<g><title>Before: about 4 MB/s</title><rect x="120" y="34" width="12" height="24" rx="3" class="bar quiet"/><text x="110" y="51" text-anchor="end" class="small">before</text><text x="140" y="51" class="small">4</text></g>
<g><title>After: about 140 MB/s</title><rect x="120" y="62" width="420" height="24" rx="3" class="bar"/><text x="110" y="79" text-anchor="end" class="small">after</text><text x="548" y="79" class="small">140</text></g>
<text x="20" y="128" class="title">compiling hello world with GCC (seconds, lower is better)</text>
<g><title>Before: 6.6 seconds</title><rect x="120" y="140" width="420" height="24" rx="3" class="bar quiet"/><text x="110" y="157" text-anchor="end" class="small">before</text><text x="548" y="157" class="small">6.6</text></g>
<g><title>After: 0.18 seconds</title><rect x="120" y="168" width="12" height="24" rx="3" class="bar"/><text x="110" y="185" text-anchor="end" class="small">after</text><text x="140" y="185" class="small">0.18</text></g>
</svg>
<figcaption>A few lines in the idle loop: 35 times the disk throughput, and a compile about 37 times faster.</figcaption>
</figure>

The same bug had been slowing down every disk read, every network packet and every key press for a month. Nothing had been slow *enough* to notice, until a compiler had to read tens of megabytes of executables.

## What's left

Everything in this part relies on there being **one processor**: scheduler state is protected by turning interrupts off, the heap too, and there's a single ready queue. Supporting several processors (**SMP**, symmetric multiprocessing) means a ready queue and locks per processor, telling the other processors when a mapping changes (TLB shootdowns), setting up each processor's own tables, and making sure a thread waiting for another to finish waits until that thread has really stopped running. The code was written to keep that possible (spinlocks are real spinlocks, even though nothing contends them yet), but it's the largest piece of work left.

Next: how a program actually asks the kernel for something, and how one kernel can speak the system call languages of Linux, FreeBSD and its own.
