# The parts I didn't say out loud

*Part 12 of a series on writing an x86-64 operating system from scratch in C++ on ca, my standard-library-free C++ library. The first eleven parts stuck to what the system does. This one is about what it was like to build.*

The other articles are deliberately dry. They explain mechanisms, show code, and list what's missing. But a project like this isn't experienced as a list of mechanisms. It's experienced as evenings where nothing boots, as one line that fixes a month-old problem, as the odd pride of watching a compiler run on something you wrote. This is the part where I get to say that.

## Real mode is the most fun I've had with a CPU

Of everything in the boot loader, unreal mode is the part I enjoyed most. There's something delightful about a trick that only works because of a hidden cache inside the CPU that Intel kept around for compatibility: switch to protected mode for three instructions, load a segment, switch back, and the limit just... stays. Real mode, but with 4 GiB of reach. It feels like finding a secret passage in a building you thought you knew.

The boot loader as a whole was the least forgiving code I wrote. In lines, it's the smallest part of the project. In time spent per line, it's probably the largest. A mistake in real mode doesn't give you an error, it gives you a machine that reboots forever, or a black screen and a blinking cursor, and you get to guess which of your 560 lines of assembly did it. So when I say the shared macro header with its `static_assert`s saved me a lot of debugging, I mean it in the most literal way: every layout bug it caught at compile time was an evening I didn't spend staring at QEMU's `-d int` output.

## The details I'm fond of

Some things aren't important, I just like them.

Every interrupt's timing is mixed into the kernel's random number generator. Keypresses, disk completions, network packets: all of it feeds ChaCha20. It costs almost nothing and it means the machine's own noise becomes entropy. I like that the kernel listens to itself.

There's a subtlety in copy-on-write that I keep coming back to. There's no page table bit that says "this page is shared". A user page with more than one reference simply *is* shared, and everything else follows from that: `mprotect` must refuse to make it writable, the kernel must unshare before writing through the direct map. No flag to keep in sync, no state that can drift. The truth is in the reference count, and only there. That kind of design makes me happy.

And the font split: rasterizing in user space, shaping in the kernel, with one header-only GSUB engine compiled on both sides. The kernel has no floating point, so it couldn't rasterize even if it wanted to. User space has no business deciding what the console shows. Each side does the part only it can do, and they share the part they both need. When the shaper came back with 0 differences against HarfBuzz on 44,604 strings, I felt the kind of satisfaction that's hard to explain to anyone who doesn't write software.

## The decision I'd defend hardest

No escape sequences on input.

I know it's the unpopular choice. Every terminal since the VT100 encodes "Up arrow" as `ESC [ A`, and every program decodes it again, and everyone has made peace with the ambiguity of a lone Escape. I haven't. The kernel knows exactly which key was pressed. Encoding that into a 1970s serial-line format just so each program can guess it back is throwing information away on purpose. So programs that want keys get key events, and the controlled screen gives full-screen programs a shared grid of cells instead of a stream of control codes. The editor, the login screen and the compositor don't emit a single escape sequence, and I'd make that call again without hesitating.

## The one I'm proud of

I'm decently proud of the compositor.

I'd had dreams of writing one for quite some time. This one is nothing but a toy: a grid of desktops, a few tiling layouts, rounded corners and shadows, an overview, a launcher, and a handful of native clients. Next to a real one it's small.

![Two terminals tiled side by side](images/os/comp-tiled.png)

But it's a compositor all the way down. Clients share buffers with it through memory the kernel maps into both, talk to it over the kernel's channels, and get their frames paced by presents. None of that existed in the kernel before the compositor needed it. Building the whole stack once, even a small one, made writing a real compositor seem a lot more realistic.

## Making ca fast

The optimisations in ca. I really enjoyed working on them.

The kernel and the programs on top of it kept giving me reasons to go back into the library's lowest layer. Searching and comparing bytes moved onto `ca::simd`, a small vector type, with loads that may read past the end of a buffer but never past the end of its page, so a search doesn't need a slow path for its last few bytes. The hash map compares sixteen control bytes at once with SSE2, or eight packed into a 64-bit word elsewhere. The kernel can't touch vector registers, so it got its own versions of the byte primitives working on 64-bit words, and copies and fills through the CPU's fast `rep movsb` and `rep stosb`. And the math library, correctly rounded, tries a fast evaluation first and only falls back to the exact, slow one when the fast result can't be proven right.

All of it made me learn more and more about CPU architecture. It made me more intimate with how the CPU works with memory, on almost a material level.

## The part I understood least, at first

Networking was the part of this system I was most lacking in understanding when I started it.

Coding didn't scare me. But networking is, for the most part, about correctness: you have to comply with a set of standards, and the other end of the wire doesn't care how clean your code is if a field is in the wrong order or a timer fires at the wrong moment. Writing a kernel's TCP/IP stack takes a degree of familiarity with those standards that I simply didn't have. Next to what I knew about memory, scheduling or file systems, I comparatively knew absolutely nothing.

So the stack is built to be easy to get right rather than complete. Everything runs in one kernel thread, with "interrupts off" as the lock, so it reads like a single-threaded program. It's not a good TCP by internet standards (no congestion control, no SACK). What it does handle is tested from the outside: a peer on the host talks to the guest's stack through QEMU's network, the way any real machine would.

## The bug that should never have happened

The idle loop bug was a stupid one. When the system had nothing to do, it went to sleep until the clock's next tick, even when something had just woken up with work to do. So everything waited a little, all the time, for about a month, and I never noticed, until GCC took six seconds to compile hello world.

Fixing it made me feel smart. It was basically a four-line change, and compiling hello world went from six seconds to under a fifth of one.

But the very fact that it happened was embarrassing. It's not a subtle bug. It's the kind of thing you'd point out in someone else's scheduler in a minute, and it sat in mine, making everything slower, for a month.

## The day I lost /home

On November 22nd I lost a home directory. Not to a kernel bug: the kernel did exactly what it should. A QEMU I'd forgotten about was still running while the build rewrote the disk image, and when it flushed its cached blocks, it flushed them right over the freshly written root.

It was a stupid way to lose data, and that's what stung. The fix went into the build, which now refuses to touch a disk any QEMU has open. But I think about it every time I see a cache: caches are promises about the future, and the future doesn't always agree.

## On ca's strictness

ca's checked access is, honestly, the most annoying feature of the library in day-to-day use. Dereferencing an unchecked `result` doesn't compile. You write the check, then the next line, then another check. It's verbose and it nags.

It's also the feature that caught the most real bugs. Every time the compiler refused my code, it was pointing at a path I'd convinced myself couldn't happen. In a kernel, those paths are exactly the ones that end in a triple fault. I've made my peace with the nagging. More than that: I now write the checks by reflex, in every ca program, kernel or not.

## A regret

The checks themselves I'd keep. Where I put them is what I'd change.

Every function in the kernel takes plain values, so every caller checks before calling. Here's how the initrd creates a file:

```cpp
# filename: kernel/fs/initrd.cpp
[[nodiscard]] static auto make_file(os::node& root, const ca::sv::str path, const ca::u32 mode, const ca::span<const ca::byte> data) noexcept -> ca::result<void> {

	ca::result<os::node*> file = os::make_node(root, path, os::node_kind::regular, mode);
	if (!file)
		return file.propagate();
	ca::u64 offset = 0U;
	ca::result<ca::usz> written = os::write_node(**file, offset, data, false);
	os::release(*file);
	if (!written)
		return written.propagate();
	if (*written != data.size()) [[unlikely]]
		return ca::failure{ca::errc::out_of_memory};
	return ca::result<void>{};
}
```

Two lines of work, and the rest is checking. Multiply that by every function in the kernel and a good part of the code is the same three lines: call, check, propagate.

I should have written more functions that take a `ca::result` or a `ca::optional` as input and check their arguments at the start. Callers could pass one call's result straight into the next, and each function would say once, at its top, what it does when its input isn't there. It's less efficient: a function checks what its caller may already have checked, and a result is passed where a plain value would do. But the code would read as what it does, with the error handling in one place per function instead of spread between every pair of calls.

## The decision that saved the most time

If I had to name one decision that saved more time than any other, it's that ca programs are plain static Linux executables. Every test program I wrote ran on my desktop first. Linux became the oracle: if a test passed there and failed in my kernel, the bug was mine, no discussion. No arguing with myself about whether the test was wrong. That one property turned weeks of uncertainty into minutes of diffing.

## Where AI helped, and where it didn't

I used AI on this project, a lot in some places and very little in others.

**The kernel.** AI didn't write a single complete file of the kernel. I did consult it, on more questions than I could recap here, and some lines started as an answer to one of them. But every kernel file was written by me.

**ca's boilerplate.** Outside the kernel, AI wrote a lot of ca's mechanical layer: primitives like `atomic` and the integer types, the system call wrappers, and almost every constant that has to agree with an operating system (system call numbers, flags, structure layouts, error codes). That work needs precision, not invention, and a wrong constant doesn't stay hidden for long here. The same programs run on Linux, so a value that disagrees with the real system shows up as soon as a test calls it.

**User programs.** I used AI pretty liberally for the programs in user space. The kernel and ca are what this project tests, and the programs are how they get exercised.

**The tests.** This is where it helped most, and not by writing tests faster. A test written by reading the code tends to assert what the code *does*, which pins today's behavior, bugs included. I used AI to check that each test was checking what's *correct* instead: that its expected values came from a specification, an oracle or Linux, not from my own implementation, and that it would fail if the code were broken. Part 11's oracles and mutation testing are where that checking happens.

## What surprised me most

GCC needed surprisingly little. I expected porting a compiler to be its own project. It was `vfork`, `PT_INTERP`, `membarrier`, and the idle fix. Everything else was already there, because weeks of chasing Linux compatibility one program at a time had quietly built the floor it needed to stand on.

And that's the real surprise of the whole project, the one that wasn't about ca at all: how much of an operating system is *compatibility*. A huge part of the kernel exists so that programs written for someone else's OS find what they expect. I started out thinking an OS is about scheduling and memory. I ended up thinking it's about keeping promises other people made.

## Was it worth it?

As an OS, it's a hobby kernel on one CPU, and I know it.

As a test of ca, it was worth far more than I expected. Every layer pushed on a different part of the library, and every gap it found came with the exact situation that exposed it. That's the best bug report a library can get, and I got thirty of them from the most demanding user I could have built.

But mostly, it was worth it for the moments. The first character on the framebuffer. The first `fork` that came back twice. The first time my login screen let me in. The first time the compositor slid between desktops and I forgot, for a second, that I'd written every layer underneath it. I don't think I'd trade those for anything.
