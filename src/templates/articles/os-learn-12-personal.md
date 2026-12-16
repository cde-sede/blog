# The parts I didn't say out loud

*Part 12 of **Building an operating system, explained**, a series on writing an x86-64 operating system from scratch in C++. The first eleven parts stuck to what the system does. This one is about what it was like to build.*

The other parts are deliberately factual. They explain mechanisms, show code, and list what's missing. But a project like this isn't experienced as a list of mechanisms. It's experienced as evenings where nothing boots, as one line that fixes a month-old problem, as the odd pride of watching a compiler run on something you wrote. This is the part where I get to say that.

Each section starts by recalling the technical side, briefly, so you can read this part on its own. The earlier parts go into the details.

## Real mode is the most fun I've had with a CPU

Part 2 explained the problem. When a PC starts, the processor is in **real mode**, the 16-bit mode of the 1978 8086, which can only reach the first megabyte of memory. The kernel has to be loaded above that. The usual answer is to switch to a more modern mode, but then you lose the BIOS, the firmware routines the boot loader uses to read the disk.

**Unreal mode** gets around it. In protected mode, each segment register has a hidden **descriptor cache** holding the segment's base and limit. Switch to protected mode, load a segment with a 4 GiB limit, switch back to real mode: the hidden cache keeps the 4 GiB limit, because real mode never reloads it.

<figure class="diagram">
<svg viewBox="0 0 760 210" role="img" aria-label="Unreal mode in three steps: in real mode the segment limit is 64 KiB; in protected mode a 4 GiB segment is loaded; back in real mode the hidden limit stays at 4 GiB">
<defs><marker id="m12a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="20" y="40" width="200" height="90" rx="8" class="box"/>
<text x="120" y="66" text-anchor="middle" class="small title">real mode</text>
<text x="120" y="90" text-anchor="middle" class="small">hidden limit: 64 KiB</text>
<text x="120" y="110" text-anchor="middle" class="small muted">BIOS available</text>
<path d="M220,85 L276,85" class="line" marker-end="url(#m12a)"/>
<rect x="280" y="40" width="200" height="90" rx="8" class="primary"/>
<text x="380" y="66" text-anchor="middle" class="small title">protected, 3 instructions</text>
<text x="380" y="90" text-anchor="middle" class="small">load a 4 GiB segment:</text>
<text x="380" y="110" text-anchor="middle" class="small">hidden limit: 4 GiB</text>
<path d="M480,85 L536,85" class="line" marker-end="url(#m12a)"/>
<rect x="540" y="40" width="200" height="90" rx="8" class="accent"/>
<text x="640" y="66" text-anchor="middle" class="small title">"unreal" mode</text>
<text x="640" y="90" text-anchor="middle" class="small">hidden limit: still 4 GiB</text>
<text x="640" y="110" text-anchor="middle" class="small muted">BIOS available too</text>
<text x="380" y="180" text-anchor="middle" class="small">real mode, but with 4 GiB of reach: read with the BIOS, copy above the first megabyte</text>
</svg>
<figcaption>A hidden cache the processor keeps for compatibility, turned into a feature.</figcaption>
</figure>

Of everything in the boot loader, unreal mode is the part I enjoyed most. There's something delightful about a trick that only works because of a hidden cache inside the CPU that Intel kept around for compatibility: switch to protected mode for three instructions, load a segment, switch back, and the limit just... stays. Real mode, but with 4 GiB of reach. It feels like finding a secret passage in a building you thought you knew.

### The least forgiving code

The boot loader as a whole was the least forgiving code I wrote. In lines, it's the smallest part of the project. In time spent per line, it's probably the largest.

The reason is what failure looks like there. In a program, a mistake gives you an error message. In a boot loader, there's nothing yet to print a message: a wrong address in a page table, a misaligned structure or a bad descriptor makes the processor fault, and with no handler installed, a fault ends in a **triple fault**, which resets the machine.

<figure class="diagram">
<svg viewBox="0 0 760 230" role="img" aria-label="A layout bug: caught at compile time by a static_assert with a file and line, or at run time as a reboot loop or a black screen with no message">
<defs><marker id="m12b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="20" y="85" width="200" height="60" rx="8" class="accent"/>
<text x="120" y="110" text-anchor="middle" class="small">a field moved, the asm</text>
<text x="120" y="128" text-anchor="middle" class="small">and the C++ disagree</text>
<path d="M220,100 L356,56" class="line" marker-end="url(#m12b)"/>
<path d="M220,130 L356,174" class="line" marker-end="url(#m12b)"/>
<rect x="360" y="20" width="380" height="70" rx="8" class="primary"/>
<text x="376" y="46" class="small"><tspan class="title">with the shared header</tspan>: a static_assert fails,</text>
<text x="376" y="68" class="small">the build stops, with the file and the line</text>
<rect x="360" y="140" width="380" height="70" rx="8" class="box"/>
<text x="376" y="166" class="small"><tspan class="title">without</tspan>: a machine that reboots forever,</text>
<text x="376" y="188" class="small">or a black screen and a blinking cursor</text>
</svg>
<figcaption>The same bug, found by the compiler or found by an evening in QEMU.</figcaption>
</figure>

A mistake in real mode doesn't give you an error, it gives you a machine that reboots forever, or a black screen and a blinking cursor, and you get to guess which of your 560 lines of assembly did it. So when I say the shared macro header with its `static_assert`s (part 2's contract between the boot loader and the kernel) saved me a lot of debugging, I mean it in the most literal way: every layout bug it caught at compile time was an evening I didn't spend staring at QEMU's `-d int` output, the log of every interrupt and fault the virtual processor goes through.

## The details I'm fond of

Some things aren't important, I just like them.

### The machine's own noise

A kernel needs random numbers: for programs that ask for them (a password salt, for example), and for its own values that outsiders must not guess, like the starting sequence numbers of TCP connections. Good randomness needs **entropy**, a source of genuinely unpredictable values, and a computer is designed to be predictable. Modern processors have an instruction that produces random bits, and the kernel uses it when it's there. But it doesn't rely on it alone.

<figure class="diagram">
<svg viewBox="0 0 760 240" role="img" aria-label="Entropy: each interrupt's timestamp counter, vector and interrupted address are mixed into a pool, which seeds the ChaCha20 generator">
<defs><marker id="m12c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="20" y="20" width="150" height="36" rx="6" class="box"/><text x="95" y="43" text-anchor="middle" class="small">a key pressed</text>
<rect x="20" y="66" width="150" height="36" rx="6" class="box"/><text x="95" y="89" text-anchor="middle" class="small">a disk finished</text>
<rect x="20" y="112" width="150" height="36" rx="6" class="box"/><text x="95" y="135" text-anchor="middle" class="small">a packet arrived</text>
<rect x="20" y="158" width="150" height="36" rx="6" class="box"/><text x="95" y="181" text-anchor="middle" class="small">the timer ticked</text>
<path d="M170,38 L256,96" class="line" marker-end="url(#m12c)"/>
<path d="M170,84 L256,104" class="line" marker-end="url(#m12c)"/>
<path d="M170,130 L256,112" class="line" marker-end="url(#m12c)"/>
<path d="M170,176 L256,120" class="line" marker-end="url(#m12c)"/>
<rect x="260" y="70" width="200" height="80" rx="8" class="primary"/>
<text x="360" y="96" text-anchor="middle" class="small">each interrupt's exact time,</text>
<text x="360" y="114" text-anchor="middle" class="small">its number and the address</text>
<text x="360" y="132" text-anchor="middle" class="small">it interrupted</text>
<path d="M460,110 L496,110" class="line" marker-end="url(#m12c)"/>
<rect x="500" y="80" width="100" height="60" rx="8" class="box"/><text x="550" y="115" text-anchor="middle" class="small">pool</text>
<path d="M600,110 L636,110" class="line" marker-end="url(#m12c)"/>
<rect x="640" y="80" width="100" height="60" rx="8" class="accent"/><text x="690" y="106" text-anchor="middle" class="small">ChaCha20</text><text x="690" y="124" text-anchor="middle" class="small muted">random bytes</text>
<text x="380" y="222" text-anchor="middle" class="small muted">nobody can predict to the processor cycle when you'll press a key or when a disk will answer</text>
</svg>
<figcaption>Every interrupt leaves a trace in the random generator.</figcaption>
</figure>

Every interrupt's timing is mixed into the kernel's random number generator. Keypresses, disk completions, network packets: all of it feeds ChaCha20 (part 4). It costs almost nothing and it means the machine's own noise becomes entropy. I like that the kernel listens to itself.

### The truth is in the reference count

Part 3 explained **copy-on-write**: when a process forks, parent and child share every page of memory, read-only, and a page is only copied when one of them writes to it. Each physical page has a **reference count**: how many mappings point to it.

<figure class="diagram">
<svg viewBox="0 0 760 230" role="img" aria-label="Copy-on-write: a page referenced twice is shared and stays read-only; after a copy each page has one reference and can be writable">
<defs><marker id="m12d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<text x="190" y="22" text-anchor="middle" class="small muted">after fork</text>
<rect x="20" y="40" width="130" height="44" rx="6" class="primary"/><text x="85" y="67" text-anchor="middle" class="small">parent</text>
<rect x="20" y="130" width="130" height="44" rx="6" class="primary"/><text x="85" y="157" text-anchor="middle" class="small">child</text>
<path d="M150,62 L236,98" class="line" marker-end="url(#m12d)"/>
<path d="M150,152 L236,116" class="line" marker-end="url(#m12d)"/>
<rect x="240" y="80" width="120" height="54" rx="6" class="accent"/><text x="300" y="104" text-anchor="middle" class="small">page</text><text x="300" y="122" text-anchor="middle" class="small">count = 2</text>
<text x="190" y="206" text-anchor="middle" class="small">count &gt; 1: shared, so read-only</text>
<line x1="400" y1="20" x2="400" y2="210" class="grid"/>
<text x="580" y="22" text-anchor="middle" class="small muted">after the child writes</text>
<rect x="430" y="40" width="130" height="44" rx="6" class="primary"/><text x="495" y="67" text-anchor="middle" class="small">parent</text>
<rect x="430" y="130" width="130" height="44" rx="6" class="primary"/><text x="495" y="157" text-anchor="middle" class="small">child</text>
<path d="M560,62 L616,62" class="line" marker-end="url(#m12d)"/>
<path d="M560,152 L616,152" class="line" marker-end="url(#m12d)"/>
<rect x="620" y="38" width="120" height="48" rx="6" class="box"/><text x="680" y="60" text-anchor="middle" class="small">page</text><text x="680" y="76" text-anchor="middle" class="small">count = 1</text>
<rect x="620" y="128" width="120" height="48" rx="6" class="box"/><text x="680" y="150" text-anchor="middle" class="small">its copy</text><text x="680" y="166" text-anchor="middle" class="small">count = 1</text>
<text x="580" y="206" text-anchor="middle" class="small">count = 1: private, may be writable</text>
</svg>
<figcaption>No flag says "shared": the reference count does.</figcaption>
</figure>

There's a subtlety in copy-on-write that I keep coming back to. There's no page table bit that says "this page is shared". A user page with more than one reference simply *is* shared, and everything else follows from that: `mprotect` (the call that changes a mapping's permissions) must refuse to make it writable, and the kernel must unshare it before writing to it through its own mapping of all memory. No flag to keep in sync, no state that can drift. The truth is in the reference count, and only there. That kind of design makes me happy.

### Each side does what only it can do

Part 8 split text drawing into three steps: **rasterizing** a font's outlines into pixels, **shaping** (choosing glyphs, including ligatures like `->` drawn as one arrow) and **blending** onto the screen. Rasterizing happens in user space, shaping and blending in the kernel, with one header-only shaping engine compiled on both sides.

The kernel has no floating point, so it couldn't rasterize even if it wanted to. User space has no business deciding what the console shows. Each side does the part only it can do, and they share the part they both need. When the shaper came back with 0 differences against HarfBuzz, the reference shaping library, on 44,604 strings, I felt the kind of satisfaction that's hard to explain to anyone who doesn't write software.

## The decision I'd defend hardest

No escape sequences on input.

A quick reminder from part 8: terminals encode special keys as byte sequences starting with the Escape character. The Up arrow arrives as the three bytes `ESC [ A`. The Escape key alone also sends `ESC`, so a program that receives `ESC` can't know whether more is coming; it waits a little and guesses. In this system, programs that want keys get **key events** instead: one record per key, with its code and modifiers.

I know it's the unpopular choice. Every terminal since the VT100 encodes "Up arrow" as `ESC [ A`, and every program decodes it again, and everyone has made peace with the ambiguity of a lone Escape. I haven't. The kernel knows exactly which key was pressed. Encoding that into a 1970s serial-line format just so each program can guess it back is throwing information away on purpose. So programs that want keys get key events, and the controlled screen gives full-screen programs a shared grid of cells instead of a stream of control codes. The editor, the login screen and the compositor don't emit a single escape sequence, and I'd make that call again without hesitating.

## The one I'm proud of

I'm decently proud of the compositor.

I'd had dreams of writing one for quite some time. This one is nothing but a toy: a grid of desktops, a few tiling layouts, rounded corners and shadows, an overview, a launcher, and a handful of native clients. Next to a real one it's small.

![Two terminals tiled side by side](images/os/comp-tiled.png)

But it's a compositor all the way down. To see what that means, here's what a single frame of a native client's window goes through, and what the kernel had to provide for it:

<figure class="diagram">
<svg viewBox="0 0 760 300" role="img" aria-label="A native client's frame: drawn into shared memory, the descriptor sent over a channel, composed by comp, flushed to the screen, then a present paces the next frame; each step relies on a kernel feature added for the compositor">
<defs><marker id="m12e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="20" y="30" width="160" height="60" rx="8" class="primary"/><text x="100" y="56" text-anchor="middle" class="small">the client draws</text><text x="100" y="74" text-anchor="middle" class="small">into a buffer</text>
<path d="M180,60 L206,60" class="line" marker-end="url(#m12e)"/>
<rect x="210" y="30" width="160" height="60" rx="8" class="primary"/><text x="290" y="56" text-anchor="middle" class="small">sends the buffer's</text><text x="290" y="74" text-anchor="middle" class="small">descriptor to comp</text>
<path d="M370,60 L396,60" class="line" marker-end="url(#m12e)"/>
<rect x="400" y="30" width="160" height="60" rx="8" class="primary"/><text x="480" y="56" text-anchor="middle" class="small">comp maps it and</text><text x="480" y="74" text-anchor="middle" class="small">composes the screen</text>
<path d="M560,60 L586,60" class="line" marker-end="url(#m12e)"/>
<rect x="590" y="30" width="150" height="60" rx="8" class="primary"/><text x="665" y="56" text-anchor="middle" class="small">the screen shows it:</text><text x="665" y="74" text-anchor="middle" class="small">"draw the next one"</text>
<rect x="20" y="150" width="160" height="60" rx="8" class="accent"/><text x="100" y="176" text-anchor="middle" class="small">memfd,</text><text x="100" y="194" text-anchor="middle" class="small">shared mappings</text>
<rect x="210" y="150" width="160" height="60" rx="8" class="accent"/><text x="290" y="176" text-anchor="middle" class="small">native channels,</text><text x="290" y="194" text-anchor="middle" class="small">descriptor passing</text>
<rect x="400" y="150" width="160" height="60" rx="8" class="accent"/><text x="480" y="176" text-anchor="middle" class="small">the pixel controlled</text><text x="480" y="194" text-anchor="middle" class="small">screen, damage flushes</text>
<rect x="590" y="150" width="150" height="60" rx="8" class="accent"/><text x="665" y="176" text-anchor="middle" class="small">presents: a count</text><text x="665" y="194" text-anchor="middle" class="small">that wakes a poll</text>
<line x1="100" y1="90" x2="100" y2="150" class="line dashed"/>
<line x1="290" y1="90" x2="290" y2="150" class="line dashed"/>
<line x1="480" y1="90" x2="480" y2="150" class="line dashed"/>
<line x1="665" y1="90" x2="665" y2="150" class="line dashed"/>
<text x="20" y="120" class="small muted">relies on</text>
<text x="380" y="250" text-anchor="middle" class="small">the top row is the compositor and its clients; the bottom row is the kernel underneath them</text>
<text x="380" y="272" text-anchor="middle" class="small muted">(parts 5 and 8)</text>
</svg>
<figcaption>One frame of one window, and the kernel features it stands on.</figcaption>
</figure>

Clients share buffers with it through memory the kernel maps into both, talk to it over the kernel's channels, and get their frames paced by presents. None of that existed in the kernel before the compositor needed it. Building the whole stack once, even a small one, made writing a real compositor seem a lot more realistic.

## Making ca fast

The optimisations in ca. I really enjoyed working on them.

The kernel and the programs on top of it kept giving me reasons to go back into the library's lowest layer. To explain what that work was, a little background on how processors read memory helps.

### Reading past the end, safely

Searching for a byte in a buffer (a newline, the end of a string) one byte at a time is slow. A processor's **vector registers** hold 16 bytes or more, and one instruction can compare all 16 at once. ca's byte searches and comparisons moved onto `ca::simd`, a small vector type, so they work 16 bytes at a time.

The tricky part is the end of the buffer. If 5 bytes are left, a 16-byte load reads 11 bytes that don't belong to you. Usually that's harmless, but if those bytes lie on the next page of memory and that page isn't mapped, the read crashes the program. The common answer is a slow byte-by-byte path for the last few bytes. ca's answer is a property of memory itself: protection works on whole **4 KiB pages**, so a load that stays inside the page of its first byte can never fault, even if it reads past the end of the buffer.

<figure class="diagram">
<svg viewBox="0 0 760 230" role="img" aria-label="Page-safe loads: a 16-byte aligned load never crosses a 4 KiB page boundary, so reading past the end of a buffer stays inside a mapped page">
<rect x="20" y="70" width="480" height="60" rx="4" class="box"/>
<text x="260" y="60" text-anchor="middle" class="small muted">one 4 KiB page: mapped, so any read inside it is safe</text>
<rect x="500" y="70" width="240" height="60" rx="4" class="empty"/>
<text x="620" y="60" text-anchor="middle" class="small muted">next page: maybe not mapped</text>
<line x1="500" y1="40" x2="500" y2="142" class="line accent-line"/>
<rect x="220" y="80" width="200" height="40" rx="3" class="primary"/>
<text x="320" y="105" text-anchor="middle" class="small">the buffer</text>
<rect x="420" y="80" width="80" height="40" rx="3" class="accent"/>
<text x="460" y="105" text-anchor="middle" class="small">past the end</text>
<text x="20" y="166" class="small">the last 16-byte load reads past the buffer's end, but its address is a multiple of 16,</text>
<text x="20" y="186" class="small">and 4096 is too: so it can't straddle the page boundary, and the extra bytes are simply ignored</text>
<text x="20" y="214" class="small muted">no slow path for the last few bytes</text>
</svg>
<figcaption>Reading a little too far is safe, as long as you never leave the page.</figcaption>
</figure>

### Sixteen comparisons at once

ca's hash map is a **Swiss table**: alongside its slots, it keeps one small **control byte** per slot (a few bits of each key's hash, or "empty"). A lookup checks a whole group of control bytes at once, and only looks at the keys whose control byte matches. On x86-64 that's sixteen bytes compared in one SSE2 instruction; elsewhere, eight bytes packed into a 64-bit integer and compared with arithmetic tricks.

### A kernel without vectors, and a math library that's always exact

The kernel can't touch vector registers (part 4: saving them on every system call would be too costly), so it got its own versions of the byte primitives working on 64-bit words, and copies and fills through the CPU's fast `rep movsb` and `rep stosb` instructions, which modern processors implement with internal wide transfers.

And the math library is **correctly rounded**: every result is the floating-point number nearest the exact mathematical answer, which most math libraries don't guarantee. Computing that exactly is slow, so it tries a fast evaluation first, and only falls back to the exact, slow one when the fast result can't be proven right.

<figure class="diagram">
<svg viewBox="0 0 760 180" role="img" aria-label="Correct rounding with a fast path: evaluate fast with an error bound; if the bound proves the rounding, return; otherwise use the slow exact evaluation">
<defs><marker id="m12f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="20" y="50" width="180" height="60" rx="8" class="primary"/><text x="110" y="76" text-anchor="middle" class="small">fast evaluation,</text><text x="110" y="94" text-anchor="middle" class="small">with an error bound</text>
<path d="M200,80 L256,80" class="line" marker-end="url(#m12f)"/>
<rect x="260" y="50" width="220" height="60" rx="8" class="box"/><text x="370" y="76" text-anchor="middle" class="small">does the bound prove which</text><text x="370" y="94" text-anchor="middle" class="small">number is nearest?</text>
<path d="M480,66 L556,40" class="line" marker-end="url(#m12f)"/>
<path d="M480,94 L556,120" class="line" marker-end="url(#m12f)"/>
<rect x="560" y="18" width="180" height="44" rx="8" class="accent"/><text x="650" y="45" text-anchor="middle" class="small">yes: return it (usually)</text>
<rect x="560" y="100" width="180" height="44" rx="8" class="box"/><text x="650" y="127" text-anchor="middle" class="small">no: slow, exact path</text>
<text x="380" y="168" text-anchor="middle" class="small muted">the answer is always the correctly rounded one; only its cost varies</text>
</svg>
<figcaption>Fast when it can prove it's right, exact when it can't.</figcaption>
</figure>

All of it made me learn more and more about CPU architecture. It made me more intimate with how the CPU works with memory, on almost a material level.

## The part I understood least, at first

Networking was the part of this system I was most lacking in understanding when I started it.

Coding didn't scare me. But networking is, for the most part, about correctness: you have to comply with a set of standards, and the other end of the wire doesn't care how clean your code is if a field is in the wrong order or a timer fires at the wrong moment. Writing a kernel's TCP/IP stack takes a degree of familiarity with those standards that I simply didn't have. Next to what I knew about memory, scheduling or file systems, I comparatively knew absolutely nothing.

So the stack is built to be easy to get right rather than complete. Everything runs in one kernel thread, with "interrupts off" as the lock, so it reads like a single-threaded program (part 7). It's not a good TCP by internet standards: no **congestion control** (slowing down when the network is overloaded) and no **SACK** (telling the sender exactly which pieces arrived, so it only resends the missing ones). What it does handle is tested from the outside: a peer on the host talks to the guest's stack through QEMU's network, the way any real machine would.

## The bug that should never have happened

Part 4 told this one in detail. When the system had nothing to do, its idle loop put the processor to sleep until the next interrupt, without first checking whether an interrupt had just woken a thread with work to do. So that thread waited for the clock's next tick, up to a millisecond, every time.

<figure class="diagram">
<svg viewBox="0 0 760 210" role="img" aria-label="Idle bug timeline: before the fix, the woken thread waits until the next timer tick; after the fix, it runs right after the disk interrupt">
<defs><marker id="m12g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<text x="20" y="40" class="small title">before</text>
<line x1="120" y1="64" x2="740" y2="64" class="line"/>
<rect x="120" y="36" width="40" height="28" rx="3" class="primary"/><text x="140" y="80" text-anchor="middle" class="small muted">read</text>
<rect x="160" y="36" width="440" height="28" rx="3" class="empty"/><text x="380" y="55" text-anchor="middle" class="small">asleep, though the reader is ready</text>
<path d="M200,22 L200,34" class="line accent-line" marker-end="url(#m12g)"/><text x="200" y="16" text-anchor="middle" class="small">disk done</text>
<path d="M600,22 L600,34" class="line" marker-end="url(#m12g)"/><text x="600" y="16" text-anchor="middle" class="small">timer tick</text>
<rect x="600" y="36" width="40" height="28" rx="3" class="primary"/><text x="620" y="80" text-anchor="middle" class="small muted">read</text>
<text x="20" y="140" class="small title">after</text>
<line x1="120" y1="164" x2="740" y2="164" class="line"/>
<rect x="120" y="136" width="40" height="28" rx="3" class="primary"/>
<rect x="160" y="136" width="40" height="28" rx="3" class="empty"/>
<path d="M200,122 L200,134" class="line accent-line" marker-end="url(#m12g)"/><text x="200" y="116" text-anchor="middle" class="small">disk done</text>
<rect x="200" y="136" width="40" height="28" rx="3" class="primary"/>
<rect x="240" y="136" width="40" height="28" rx="3" class="empty"/>
<rect x="280" y="136" width="40" height="28" rx="3" class="primary"/>
<rect x="320" y="136" width="40" height="28" rx="3" class="empty"/>
<rect x="360" y="136" width="40" height="28" rx="3" class="primary"/>
<text x="420" y="155" class="small">... many reads in the same time</text>
<text x="380" y="200" text-anchor="middle" class="small muted">(not to scale: the disk answers in microseconds, the tick comes every millisecond)</text>
</svg>
<figcaption>One missing check, paid on every disk read for a month.</figcaption>
</figure>

The idle loop bug was a stupid one. So everything waited a little, all the time, for about a month, and I never noticed, until GCC took six seconds to compile hello world.

Fixing it made me feel smart. It was basically a four-line change, and compiling hello world went from six seconds to under a fifth of one.

But the very fact that it happened was embarrassing. It's not a subtle bug. It's the kind of thing you'd point out in someone else's scheduler in a minute, and it sat in mine, making everything slower, for a month.

## The day I lost /home

On November 22nd I lost a home directory. Not to a kernel bug: the kernel did exactly what it should.

The setup matters. The system's disk is a file on my desktop, `build/disk.img`, which QEMU uses as the virtual machine's disk. The build writes a fresh root file system into that file whenever the system changes. And the running guest, like any operating system, keeps recently used disk blocks in memory (part 6's **block cache**), and writes the changed ones back later.

<figure class="diagram">
<svg viewBox="0 0 760 260" role="img" aria-label="Lost home: a forgotten QEMU holds cached blocks; the build rewrites the disk image; the guest flushes its old cached blocks over the new root; the fix refuses to rewrite a disk that a QEMU has open">
<defs><marker id="m12h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="20" y="30" width="220" height="70" rx="8" class="primary"/>
<text x="130" y="56" text-anchor="middle" class="small">1. a forgotten QEMU, still</text>
<text x="130" y="76" text-anchor="middle" class="small">running, with cached blocks</text>
<path d="M240,65 L276,65" class="line" marker-end="url(#m12h)"/>
<rect x="280" y="30" width="220" height="70" rx="8" class="primary"/>
<text x="390" y="56" text-anchor="middle" class="small">2. the build rewrites the</text>
<text x="390" y="76" text-anchor="middle" class="small">root inside disk.img</text>
<path d="M500,65 L536,65" class="line" marker-end="url(#m12h)"/>
<rect x="540" y="30" width="200" height="70" rx="8" class="accent"/>
<text x="640" y="56" text-anchor="middle" class="small">3. the guest flushes its</text>
<text x="640" y="76" text-anchor="middle" class="small">old blocks over the new root</text>
<text x="380" y="140" text-anchor="middle" class="small">the guest's cache described a disk that no longer existed, and it wrote that disk back</text>
<rect x="160" y="170" width="440" height="60" rx="8" class="box"/>
<text x="380" y="196" text-anchor="middle" class="small"><tspan class="title">the fix</tspan>: the build refuses to install</text>
<text x="380" y="216" text-anchor="middle" class="small">while any QEMU has the disk open</text>
</svg>
<figcaption>How a cache wrote valid blocks over a newer disk.</figcaption>
</figure>

A QEMU I'd forgotten about was still running while the build rewrote the disk image, and when it flushed its cached blocks, it flushed them right over the freshly written root.

It was a stupid way to lose data, and that's what stung. The fix went into the build, which now refuses to touch a disk any QEMU has open. But I think about it every time I see a cache: caches are promises about the future, and the future doesn't always agree.

## On ca's strictness

Part 11 described ca's **checked access**: a `ca::result` holds either a value or an error, and using the value without checking which one it holds doesn't compile.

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

<figure class="diagram">
<svg viewBox="0 0 760 250" role="img" aria-label="Where the checks go: today each caller checks between every pair of calls; the alternative has each function check its input once at its top, so calls can be chained">
<defs><marker id="m12i" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<text x="190" y="22" text-anchor="middle" class="small title">today: the caller checks</text>
<rect x="40" y="36" width="300" height="30" rx="4" class="primary"/><text x="190" y="56" text-anchor="middle" class="small">call A</text>
<rect x="40" y="70" width="300" height="30" rx="4" class="box"/><text x="190" y="90" text-anchor="middle" class="small">check, propagate</text>
<rect x="40" y="104" width="300" height="30" rx="4" class="primary"/><text x="190" y="124" text-anchor="middle" class="small">call B with A's value</text>
<rect x="40" y="138" width="300" height="30" rx="4" class="box"/><text x="190" y="158" text-anchor="middle" class="small">check, propagate</text>
<rect x="40" y="172" width="300" height="30" rx="4" class="primary"/><text x="190" y="192" text-anchor="middle" class="small">call C with B's value</text>
<line x1="380" y1="20" x2="380" y2="240" class="grid"/>
<text x="570" y="22" text-anchor="middle" class="small title">the alternative: the callee checks</text>
<rect x="420" y="36" width="300" height="30" rx="4" class="primary"/><text x="570" y="56" text-anchor="middle" class="small">C(B(A(...)))</text>
<path d="M570,66 L570,96" class="line" marker-end="url(#m12i)"/>
<rect x="420" y="100" width="300" height="64" rx="4" class="box"/>
<text x="570" y="124" text-anchor="middle" class="small">each of A, B, C takes a result, and says</text>
<text x="570" y="144" text-anchor="middle" class="small">once, at its top, what a missing input means</text>
<text x="570" y="196" text-anchor="middle" class="small muted">more checks run, but the code reads as what it does</text>
<text x="190" y="232" text-anchor="middle" class="small muted">a sketch of the two shapes, not real code</text>
</svg>
<figcaption>The same checks, in two places: between every pair of calls, or once at the top of each function.</figcaption>
</figure>

I should have written more functions that take a `ca::result` or a `ca::optional` as input and check their arguments at the start. Callers could pass one call's result straight into the next, and each function would say once, at its top, what it does when its input isn't there. It's less efficient: a function checks what its caller may already have checked, and a result is passed where a plain value would do. But the code would read as what it does, with the error handling in one place per function instead of spread between every pair of calls.

Here's a sketch of what that could have looked like for the same file creation. It's not the kernel's code: `write_whole` and `expect_written` don't exist, they're what the style would have produced.

```cpp
[[nodiscard]] auto write_whole(const ca::result<os::node*> file, const ca::span<const ca::byte> data) noexcept -> ca::result<ca::usz> {

	if (!file)
		return file.propagate();
	ca::u64 offset = 0U;
	ca::result<ca::usz> written = os::write_node(**file, offset, data, false);
	os::release(*file);
	return written;
}

[[nodiscard]] auto expect_written(const ca::result<ca::usz> written, const ca::usz size) noexcept -> ca::result<void> {

	if (!written)
		return written.propagate();
	if (*written != size) [[unlikely]]
		return ca::failure{ca::errc::out_of_memory};
	return ca::result<void>{};
}

[[nodiscard]] static auto make_file(os::node& root, const ca::sv::str path, const ca::u32 mode, const ca::span<const ca::byte> data) noexcept -> ca::result<void> {

	return expect_written(write_whole(os::make_node(root, path, os::node_kind::regular, mode), data), data.size());
}
```

The checks are all still there, but each one lives at the top of the function whose input it is about. `make_file` now says what it does in one line: make a node, write the whole data into it, expect it all to be written. And `write_whole` and `expect_written` can be reused by every caller that has a result in hand, without unwrapping it first.

### The price: default values

That style works as long as every function in the chain returns a `ca::result` itself, so that a missing input can travel on as an error. It breaks down at the functions that return a plain value. If a function takes an optional input but returns, say, a name, it still has to return *some* name when its input isn't there. Take a music player:

```cpp
[[nodiscard]] auto title_of(const ca::optional<track>& current) noexcept -> ca::sv::str {

	if (!current)
		return "unknown";
	return current->title();
}
```

The player can show "unknown", and the code keeps running. But "unknown" is a **default value**: a value that technically works, but represents an error state. The type of a song now has to be able to represent "no song", and everything that receives the title (a playlist, a history, a search) gets a value that looks valid and isn't. Written that way across a whole kernel, every type grows its own `unknown`: a node with no name, a size of 0 that means "no size", a process with no process behind it. The error stops being visible in the types, and becomes data that every consumer has to know to look for.

So the code would read better, at the cost of default values everywhere. With the checks at the call site, a missing value never gets past the line that produced it.

## The decision that saved the most time

Part 1 introduced it: ca programs are plain **static Linux executables**, with no dependency on anything installed. The same file runs on my desktop's Linux and in this OS, unchanged.

<figure class="diagram">
<svg viewBox="0 0 760 220" role="img" aria-label="Linux as the oracle: the same test binary runs on Linux and in the OS; if it passes on Linux and fails in the OS, the bug is in the kernel">
<defs><marker id="m12j" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="290" y="20" width="180" height="50" rx="8" class="accent"/><text x="380" y="50" text-anchor="middle" class="small">one test binary</text>
<path d="M330,70 L200,112" class="line" marker-end="url(#m12j)"/>
<path d="M430,70 L560,112" class="line" marker-end="url(#m12j)"/>
<rect x="90" y="116" width="220" height="50" rx="8" class="primary"/><text x="200" y="138" text-anchor="middle" class="small">on Linux</text><text x="200" y="156" text-anchor="middle" class="small muted">say, 52 checks pass</text>
<rect x="450" y="116" width="220" height="50" rx="8" class="primary"/><text x="560" y="138" text-anchor="middle" class="small">in my kernel</text><text x="560" y="156" text-anchor="middle" class="small muted">and 51 here</text>
<text x="380" y="204" text-anchor="middle" class="small">same binary, different answer: the difference is the kernel, so the bug is mine</text>
</svg>
<figcaption>Linux as the reference: any disagreement points at the kernel.</figcaption>
</figure>

If I had to name one decision that saved more time than any other, it's that one. Every test program I wrote ran on my desktop first. Linux became the oracle: if a test passed there and failed in my kernel, the bug was mine, no discussion. No arguing with myself about whether the test was wrong. That one property turned weeks of uncertainty into minutes of diffing.

## Where AI helped, and where it didn't

I used AI on this project, a lot in some places and very little in others.

**The kernel.** AI didn't write a single complete file of the kernel. I did consult it, on more questions than I could recap here, and some lines started as an answer to one of them. But every kernel file was written by me.

**ca's boilerplate.** Boilerplate is code that has to exist but that involves no real decisions. ca has a lot of it, and outside the kernel AI wrote much of it: primitives like `atomic` (operations the processor performs in one indivisible step) and the integer types, the wrappers that make system calls (part 5), and almost every constant that has to agree with an operating system: system call numbers, flags, the layouts of the structures the kernel and programs exchange, and error codes. That work needs precision, not invention, and a wrong constant doesn't stay hidden for long here. The same programs run on Linux (part 1), so a value that disagrees with the real system shows up as soon as a test calls it.

**User programs.** I used AI pretty liberally for the programs in user space (part 9). The kernel and ca are what this project tests, and the programs are how they get exercised.

**The tests.** This is where it helped most, and not by writing tests faster. A test written by reading the code tends to assert what the code *does*. It then *pins* today's behavior, bugs included: it passes now, and it will complain if anyone fixes the bug. I used AI to check that each test was checking what's *correct* instead: that its expected values came from a specification, an oracle or Linux, not from my own implementation, and that it would fail if the code were broken. Part 11's oracles and mutation testing are where that checking happens.

## What surprised me most

GCC needed surprisingly little. I expected porting a compiler to be its own project. It was `vfork` (a cheaper fork for starting each compiler stage), `PT_INTERP` (starting the dynamic loader named in a program's header), `membarrier` (a memory-barrier call), and the idle fix. Everything else was already there, because weeks of chasing Linux compatibility one program at a time had quietly built the floor it needed to stand on.

And that's the real surprise of the whole project, the one that wasn't about ca at all: how much of an operating system is *compatibility*. A huge part of the kernel exists so that programs written for someone else's OS find what they expect: Linux's system call numbers and structure layouts, its error codes, its `/proc` files, its terminal settings, and FreeBSD's whole second set of them. I started out thinking an OS is about scheduling and memory. I ended up thinking it's about keeping promises other people made.

## Was it worth it?

As an OS, it's a hobby kernel on one CPU, and I know it.

As a test of ca, it was worth far more than I expected. Every layer pushed on a different part of the library, and every gap it found came with the exact situation that exposed it. That's the best bug report a library can get, and I got thirty of them from the most demanding user I could have built.

But mostly, it was worth it for the moments. The first character on the framebuffer. The first `fork` that came back twice. The first time my login screen let me in. The first time the compositor slid between desktops and I forgot, for a second, that I'd written every layer underneath it. I don't think I'd trade those for anything.
