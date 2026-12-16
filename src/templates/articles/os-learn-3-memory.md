# How a kernel manages memory

*Part 3 of **Building an operating system, explained**, a series on writing an x86-64 operating system from scratch in C++.*

When the boot loader jumps to the kernel, the kernel has very little: the first gigabyte of memory is visible through three temporary mappings, and that's it. There's no `malloc`, no `new`, nothing that hands out memory. And without an allocator, most of ca is out of reach: no maps, no growable arrays, no strings longer than a few characters.

This part builds memory management from the ground up. First the hardware idea that every modern operating system relies on, **virtual memory**. Then the kernel's two allocators: one that hands out whole pages, one for small objects. Then how programs get memory, how `fork` copies a program without copying its memory, and what happens when memory runs out.

## Physical memory and virtual memory

**Physical memory** is the RAM chips: a long row of bytes, each with an address from 0 to the size of your RAM. In the early days, programs used physical addresses directly. Load a program at address 100,000, and its variables are at 100,000 and up.

That has serious problems once several programs run at once:

- **No isolation.** Any program can read or overwrite any other program's memory, or the kernel's.
- **Fragmentation.** A program that needs 10 MB needs 10 MB *in one piece*, even if there's 50 MB free in scattered bits.
- **Programs must know where they'll be loaded**, since their addresses are physical.

The answer, on every modern processor, is **virtual memory**. Programs don't use physical addresses at all. Every address a program uses is *virtual*, and the processor translates it to a physical address on every single memory access, using tables that the kernel prepares: the **page tables**.

Memory is translated in fixed-size chunks called **pages**, 4 KiB on x86-64. The page tables say, for each page of virtual addresses, which page of physical memory (a **frame**) it corresponds to, and what's allowed there: reading, writing, executing, access from ring 3.

<figure class="diagram">
<svg viewBox="0 0 760 330" role="img" aria-label="Two programs each have their own virtual address space, mapped by page tables onto scattered physical frames">
<defs><marker id="m3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<text x="20" y="22" class="title">program A</text>
<text x="20" y="40" class="small muted">its virtual addresses</text>
<rect x="20" y="52" width="150" height="34" rx="4" class="primary"/><text x="95" y="74" text-anchor="middle" class="small">page 0: code</text>
<rect x="20" y="88" width="150" height="34" rx="4" class="primary"/><text x="95" y="110" text-anchor="middle" class="small">page 1: data</text>
<rect x="20" y="124" width="150" height="34" rx="4" class="primary"/><text x="95" y="146" text-anchor="middle" class="small">page 2: stack</text>
<text x="20" y="200" class="title">program B</text>
<text x="20" y="218" class="small muted">its virtual addresses</text>
<rect x="20" y="230" width="150" height="34" rx="4" class="accent"/><text x="95" y="252" text-anchor="middle" class="small">page 0: code</text>
<rect x="20" y="266" width="150" height="34" rx="4" class="accent"/><text x="95" y="288" text-anchor="middle" class="small">page 1: data</text>
<text x="590" y="22" class="title">physical RAM</text>
<text x="590" y="40" class="small muted">frames of 4 KiB</text>
<rect x="590" y="52" width="150" height="30" rx="3" class="accent"/><text x="665" y="72" text-anchor="middle" class="small">B data</text>
<rect x="590" y="84" width="150" height="30" rx="3" class="box"/><text x="665" y="104" text-anchor="middle" class="small muted">free</text>
<rect x="590" y="116" width="150" height="30" rx="3" class="primary"/><text x="665" y="136" text-anchor="middle" class="small">A stack</text>
<rect x="590" y="148" width="150" height="30" rx="3" class="box"/><text x="665" y="168" text-anchor="middle" class="small">kernel</text>
<rect x="590" y="180" width="150" height="30" rx="3" class="primary"/><text x="665" y="200" text-anchor="middle" class="small">A code</text>
<rect x="590" y="212" width="150" height="30" rx="3" class="accent"/><text x="665" y="232" text-anchor="middle" class="small">B code</text>
<rect x="590" y="244" width="150" height="30" rx="3" class="box"/><text x="665" y="264" text-anchor="middle" class="small muted">free</text>
<rect x="590" y="276" width="150" height="30" rx="3" class="primary"/><text x="665" y="296" text-anchor="middle" class="small">A data</text>
<path d="M170,69 L586,195" class="line" marker-end="url(#m3a)"/>
<path d="M170,105 L586,291" class="line" marker-end="url(#m3a)"/>
<path d="M170,141 L586,131" class="line" marker-end="url(#m3a)"/>
<path d="M170,247 L586,227" class="line dashed" marker-end="url(#m3a)"/>
<path d="M170,283 L586,67" class="line dashed" marker-end="url(#m3a)"/>
<text x="380" y="322" text-anchor="middle" class="small muted">each program has its own page tables; neither can name the other's frames</text>
</svg>
<figcaption>Both programs believe their code starts at page 0. The page tables send each one to different physical frames.</figcaption>
</figure>

This one mechanism solves all three problems:

- **Isolation**: a program can only reach the frames its page tables point to. Program A has no virtual address that leads to program B's memory, so it can't touch it, however hard it tries.
- **No fragmentation**: consecutive virtual pages can point to frames scattered anywhere.
- **Fixed addresses**: every program can be built to run at the same virtual address, since each has its own tables.

The kernel gets something else out of it: control. Switching programs means switching page tables, which is a single register, `CR3`, holding the physical address of the top-level table.

### How a translation works

On x86-64, virtual addresses are 48 bits (the upper bits must copy bit 47, which splits the 64-bit space into a lower and an upper half). The page tables form a tree with four levels, each table holding 512 entries of 8 bytes, exactly one 4 KiB page. The processor cuts the address into five parts: four indexes of 9 bits (since 2<sup>9</sup> = 512), one per level, and a 12-bit offset within the final page (2<sup>12</sup> = 4096).

<figure class="diagram">
<svg viewBox="0 0 760 330" role="img" aria-label="A 48-bit virtual address is split into four 9-bit table indexes and a 12-bit offset; the processor walks four tables from CR3 to the physical frame">
<defs><marker id="m3b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<text x="20" y="24" class="small muted">a 48-bit virtual address</text>
<rect x="20" y="34" width="130" height="40" rx="4" class="primary"/><text x="85" y="59" text-anchor="middle" class="small">level 4: 9 bits</text>
<rect x="150" y="34" width="130" height="40" rx="4" class="primary"/><text x="215" y="59" text-anchor="middle" class="small">level 3: 9 bits</text>
<rect x="280" y="34" width="130" height="40" rx="4" class="primary"/><text x="345" y="59" text-anchor="middle" class="small">level 2: 9 bits</text>
<rect x="410" y="34" width="130" height="40" rx="4" class="primary"/><text x="475" y="59" text-anchor="middle" class="small">level 1: 9 bits</text>
<rect x="540" y="34" width="200" height="40" rx="4" class="accent"/><text x="640" y="59" text-anchor="middle" class="small">offset: 12 bits</text>
<text x="20" y="128" class="small mono">CR3</text>
<path d="M52,124 L66,124" class="line" marker-end="url(#m3b)"/>
<rect x="70" y="100" width="90" height="150" rx="4" class="box"/><text x="115" y="270" text-anchor="middle" class="small">table 4</text>
<rect x="200" y="100" width="90" height="150" rx="4" class="box"/><text x="245" y="270" text-anchor="middle" class="small">table 3</text>
<rect x="330" y="100" width="90" height="150" rx="4" class="box"/><text x="375" y="270" text-anchor="middle" class="small">table 2</text>
<rect x="460" y="100" width="90" height="150" rx="4" class="box"/><text x="505" y="270" text-anchor="middle" class="small">table 1</text>
<rect x="590" y="100" width="150" height="150" rx="4" class="accent"/><text x="665" y="270" text-anchor="middle" class="small">the frame (4 KiB)</text>
<rect x="74" y="150" width="82" height="16" rx="2" class="primary"/>
<rect x="204" y="190" width="82" height="16" rx="2" class="primary"/>
<rect x="334" y="120" width="82" height="16" rx="2" class="primary"/>
<rect x="464" y="210" width="82" height="16" rx="2" class="primary"/>
<rect x="594" y="170" width="142" height="16" rx="2" class="primary"/>
<path d="M156,158 L196,104" class="line" marker-end="url(#m3b)"/>
<path d="M286,198 L326,104" class="line" marker-end="url(#m3b)"/>
<path d="M416,128 L456,104" class="line" marker-end="url(#m3b)"/>
<path d="M546,218 L586,104" class="line" marker-end="url(#m3b)"/>
<path d="M85,74 L110,148" class="line dashed"/>
<path d="M215,74 L240,188" class="line dashed"/>
<path d="M345,74 L370,118" class="line dashed"/>
<path d="M475,74 L500,208" class="line dashed"/>
<path d="M640,74 L660,168" class="line dashed"/>
<text x="380" y="306" text-anchor="middle" class="small muted">each index picks one of 512 entries; each entry gives the physical address of the next table</text>
</svg>
<figcaption>A page-table walk: four lookups, then the offset picks the byte in the frame.</figcaption>
</figure>

Four memory reads per access would be very slow, so the processor keeps recent translations in a small cache, the **TLB** (translation lookaside buffer). The kernel has to tell it when it changes a mapping, otherwise the processor may keep using the old one.

An entry at level 2 can also stop the walk early and map a 2 MiB page directly (and at level 3, a 1 GiB page). That's what the boot loader did in part 2: its single level-2 table of 512 entries of 2 MiB covers 1 GiB.

### Page faults are a feature

What happens when a program uses an address whose page isn't mapped, or writes to a read-only page? The processor stops the instruction and raises a **page fault**: it jumps into the kernel, with the faulting address in a register and a code saying what was attempted.

A page fault isn't necessarily an error. It's the kernel's chance to *do something*: map the page now, copy it, read it from a file, and let the instruction run again as if nothing happened. Several features below are built on exactly that. Only when the kernel finds no good reason for the access does the program get killed (that's the "segmentation fault" you've probably seen).

<div class="keypoints">

In short

- Programs use virtual addresses; the processor translates them through page tables, page by page (4 KiB).
- Each program has its own page tables, so it can't see other programs' memory.
- A translation walks four tables; the TLB caches the results.
- A page fault hands control to the kernel, which can fix the situation and retry the instruction.

</div>

## The kernel's map of its own address space

Early in `os_main`, the kernel builds its own page tables to replace the boot loader's temporary ones. The **lower half** of the address space belongs to programs. The kernel lives in the **upper half**, which is mapped identically in every program's page tables. That way, a system call doesn't have to switch page tables: the kernel is already there, just protected from ring 3.

Keeping the upper half identical everywhere is cheaper than it sounds. The top-level table has 512 entries, and the upper half is its last 256. At boot, the kernel gives each of those 256 entries a table of its own, even if it's empty. Every program's top-level table then copies the same 256 entries, so all programs point at the *same* kernel tables below them: anything the kernel maps later appears in every program at once, without touching their tables.

<figure class="diagram">
<svg viewBox="0 0 760 420" role="img" aria-label="The 64-bit address space: programs in the lower half, a hole, the kernel's regions in the upper half">
<rect x="20" y="20" width="300" height="90" rx="6" class="primary"/>
<text x="170" y="58" text-anchor="middle" class="title">programs</text>
<text x="170" y="80" text-anchor="middle" class="small">the lower half, private to each one</text>
<text x="330" y="28" class="small mono">0x0000000000000000</text>
<text x="330" y="106" class="small mono">0x00007fffffffffff</text>
<rect x="20" y="114" width="300" height="50" rx="6" class="empty"/>
<text x="170" y="144" text-anchor="middle" class="small muted">a huge hole: addresses that don't exist</text>
<rect x="20" y="168" width="300" height="38" rx="4" class="accent"/><text x="34" y="192" class="small">the direct map: all of RAM</text>
<text x="330" y="192" class="small mono">0xffff800000000000</text>
<rect x="20" y="208" width="300" height="38" rx="4" class="accent"/><text x="34" y="232" class="small">device windows</text>
<text x="330" y="232" class="small mono">0xffffc00000000000</text>
<rect x="20" y="248" width="300" height="38" rx="4" class="accent"/><text x="34" y="272" class="small">kernel stacks, with guards</text>
<text x="330" y="272" class="small mono">0xffffe00000000000</text>
<rect x="20" y="288" width="300" height="38" rx="4" class="accent"/><text x="34" y="312" class="small">kernel buffers (1 TiB region)</text>
<rect x="20" y="328" width="300" height="38" rx="4" class="accent"/><text x="34" y="352" class="small">the kernel's code and data</text>
<text x="330" y="352" class="small mono">0xffffffff80100000</text>
<rect x="20" y="368" width="300" height="38" rx="4" class="accent"/><text x="34" y="392" class="small">kernel modules (768 MiB)</text>
<text x="330" y="392" class="small mono">0xffffffffc0000000</text>
<text x="540" y="240" class="small muted">the upper half:</text>
<text x="540" y="258" class="small muted">the same in every</text>
<text x="540" y="276" class="small muted">program, reachable</text>
<text x="540" y="294" class="small muted">only from ring 0</text>
</svg>
<figcaption>The kernel's half of the address space, top to bottom. Not to scale: the hole alone is millions of times bigger than all of RAM.</figcaption>
</figure>

Each region has a job:

- **The direct map** is the workhorse. All of physical RAM is mapped there in one piece, so turning a physical address into a usable pointer is a single addition. The kernel never has to create a temporary mapping to look at a frame: page tables, file data and buffers for devices are all reached through it.
- **Device windows**: devices like the graphics card expose their registers and their memory at physical addresses. The kernel maps them here, with caching settings appropriate for devices.
- **Kernel stacks**: each thread (part 4) has its own kernel stack. Each gets a 64 KiB slot, of which only 32 KiB are mapped. The unmapped rest is a **guard**: if a stack overflows, it runs into an unmapped page and faults immediately, instead of silently overwriting the neighbouring stack.
- **Kernel buffers**: large allocations, built from frames scattered anywhere in RAM but mapped side by side here, so they look contiguous.
- **The kernel image**, where its code and data were loaded. It's not one big writable block: code is read-only and executable, constants are read-only, data is writable but not executable.
- **Modules**: code loaded into the kernel while it runs (part 6).

### Protections the processor enforces

Each page-table entry carries permission bits, and modern processors add a few more checks. The kernel turns all of these on:

| Protection | What it prevents |
|---|---|
| **NX** (no-execute) | running data as code: a buffer overflow can't inject instructions into a data page |
| **SMEP** | the kernel executing code from a program's pages, a classic way to take over a kernel |
| **SMAP** | the kernel even *reading* a program's pages, unless it explicitly says it means to |
| **Guard pages** | stack overflows silently corrupting other memory |
| **Separate fault stacks** | a stack overflow in the kernel making its own crash report impossible |

The last line deserves a word. If the kernel's stack overflows, the processor tries to report the fault by pushing information... on the overflowing stack, which faults again. On x86-64 that's a *double fault*, and if that fails too, a *triple fault*, which resets the machine without a word. The kernel avoids it by giving double faults (and two other critical events) their own small stacks, which the processor switches to automatically. So even a stack overflow produces a readable report.

I tested each of these protections the adversarial way: build a scratch copy of the kernel with code that *deliberately* overflows a stack, executes a program's page, or reads a program's pointer, boot it, and check that the protection fires. A protection only counts once a test has seen it work.

## Handing out frames: the buddy allocator

Now the allocators. At the bottom, the kernel needs to hand out physical frames: for page tables, for programs' memory, for everything else. The boot loader's memory map (part 2) says which ranges of RAM are usable, and they all go to the **frame allocator**.

It uses a classic design, the **buddy allocator**. Memory is managed in blocks of 2<sup>k</sup> frames, where *k* is the block's **order**: order 0 is one frame (4 KiB), order 1 is two frames (8 KiB), up to order 10, which is 1024 frames (4 MiB). Every block is aligned to its own size. There's one free list per order.

- **To allocate** a block of order *k*: take one from the order-*k* list. If it's empty, take a bigger block, split it in two halves, keep one half and put the other on the list below. Repeat until you're at order *k*.
- **To free** a block: look at its **buddy**, the other half of the bigger block it was split from. If the buddy is free too, merge them back into the bigger block, and try again one order up.

<figure class="diagram">
<svg viewBox="0 0 760 330" role="img" aria-label="Buddy allocator: splitting an 8-frame block to get one frame, then merging back when it is freed">
<text x="20" y="22" class="title">Allocating one frame (order 0) when only an order-3 block is free</text>
<text x="20" y="56" class="small muted">order 3</text>
<rect x="110" y="38" width="560" height="30" rx="3" class="box"/><text x="390" y="58" text-anchor="middle" class="small">8 frames, free</text>
<text x="20" y="100" class="small muted">split</text>
<rect x="110" y="82" width="278" height="30" rx="3" class="box"/><text x="249" y="102" text-anchor="middle" class="small">4 frames</text>
<rect x="392" y="82" width="278" height="30" rx="3" class="primary"/><text x="531" y="102" text-anchor="middle" class="small">4 frames: to the order-2 list</text>
<text x="20" y="144" class="small muted">split</text>
<rect x="110" y="126" width="137" height="30" rx="3" class="box"/><text x="178" y="146" text-anchor="middle" class="small">2 frames</text>
<rect x="251" y="126" width="137" height="30" rx="3" class="primary"/><text x="319" y="146" text-anchor="middle" class="small">to order 1</text>
<text x="20" y="188" class="small muted">split</text>
<rect x="110" y="170" width="66" height="30" rx="3" class="accent"/><text x="143" y="190" text-anchor="middle" class="small">yours</text>
<rect x="180" y="170" width="67" height="30" rx="3" class="primary"/><text x="213" y="190" text-anchor="middle" class="small">order 0</text>
<text x="410" y="150" class="small">three splits; the unused halves</text>
<text x="410" y="168" class="small">go to the free lists of their order</text>
<line x1="20" y1="222" x2="740" y2="222" class="grid"/>
<text x="20" y="250" class="title">Freeing it again</text>
<text x="20" y="278" class="small">its buddy (order 0) is free: merge into 2 frames; that one's buddy (order 1) is free: merge into 4;</text>
<text x="20" y="298" class="small">and again into 8. Memory ends up exactly as it started: one free order-3 block.</text>
</svg>
<figcaption>Splitting on the way down, merging on the way up. A block's buddy is found from its address alone: flip one bit.</figcaption>
</figure>

The nice property is that finding a buddy is trivial: since blocks are aligned to their size, the buddy of a block of order *k* is at the block's address with bit *k* of its frame number flipped. No search needed.

Each frame has a small descriptor, and the descriptor *is* the link in its free list:

```cpp
# filename: kernel/memory/physical_memory.hpp
struct frame final : public ca::list_link<os::frame, os::free_list_tag> {
		using self = os::frame;
		os::frame_state _state{os::frame_state::reserved};
		ca::u8 _order{0U};
		ca::u32 _references{0U};
}; // struct frame
```

The free lists are `ca::intrusive_list`s. An **intrusive list** doesn't allocate anything: instead of the list holding nodes that point to elements, the link lives *inside* the element itself (that's what inheriting from `ca::list_link` adds). That's exactly what an allocator needs, since it can't allocate memory to keep track of free memory. ca's intrusive list also traps if you link an element that's already linked, so a frame freed twice stops the kernel immediately instead of quietly corrupting a free list.

The `_references` counter will matter below, for `fork`.

## Speaking ca's allocator language

Here's where the design of ca pays off. Most C++ code allocates with `new`, which goes to one global heap. ca has no global heap: every container takes an **allocator** as a type parameter, and an allocator is any type with this shape:

```cpp
auto allocate(ca::usz size, ca::usz alignment) -> ca::result<ca::allocation>;
auto deallocate(ca::allocation block, ca::usz alignment) -> void;
static constexpr bool STATELESS = true;   // when the allocator has no data of its own
```

`allocate` returns a `ca::result`, so running out of memory is an ordinary error, not a crash or an exception. And a **stateless** allocator is an empty class: a container holding one costs no extra bytes.

So the kernel's frame allocator is simply a class with that shape:

```cpp
# filename: kernel/memory/physical_memory.hpp
class frame_allocator final {

	public:

		static constexpr bool STATELESS = true;
		static constexpr ca::usz ALIGNMENT = os::PAGE_SIZE;

		[[nodiscard]] auto allocate(ca::usz size, ca::usz alignment) const noexcept -> ca::result<ca::allocation>;

		[[nodiscard]] auto allocate_zeroed(ca::usz size, ca::usz alignment) const noexcept -> ca::result<ca::allocation>;

		auto deallocate(ca::allocation block, ca::usz alignment) const noexcept -> void;

}; // class frame_allocator
```

It rounds the size up to a power of two number of pages, takes a buddy block of that order, and returns its address in the direct map. Any ca container can now be given `os::frame_allocator` and live on whole pages.

## Small objects: the heap

Whole pages are too coarse for most kernel objects. A thread's descriptor, an entry in a directory or a network address cache entry take tens or hundreds of bytes; giving each of them 4 KiB would waste almost all of it. The kernel needs a **heap** for small objects.

The usual design for a kernel heap, and the one ca's heap uses, is based on **size classes**. Instead of carving arbitrary sizes, the heap rounds each request up to one of a few fixed sizes (say 16, 32, 48, 64 bytes...). It takes a **span** (a few pages) from the frame allocator for each size class, and cuts it into equal slots. Allocating is taking a free slot; freeing is giving it back.

<figure class="diagram">
<svg viewBox="0 0 760 250" role="img" aria-label="Heap: a span of pages for the 64-byte class cut into equal slots, some used, some free">
<defs><marker id="m3c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<text x="20" y="24" class="small">a request for 50 bytes (sizes here are an example)</text>
<path d="M150,32 L150,56" class="line" marker-end="url(#m3c)"/>
<text x="160" y="50" class="small muted">rounded up to its size class: 64</text>
<text x="20" y="84" class="small muted">a span for the 64-byte class, taken from the frame allocator</text>
<text x="738" y="84" text-anchor="end" class="small">filled: in use, plain: free</text>
<g>
<rect x="20" y="96" width="70" height="40" rx="3" class="accent"/>
<rect x="92" y="96" width="70" height="40" rx="3" class="accent"/>
<rect x="164" y="96" width="70" height="40" rx="3" class="box"/>
<rect x="236" y="96" width="70" height="40" rx="3" class="accent"/>
<rect x="308" y="96" width="70" height="40" rx="3" class="box"/>
<rect x="380" y="96" width="70" height="40" rx="3" class="box"/>
<rect x="452" y="96" width="70" height="40" rx="3" class="accent"/>
<rect x="524" y="96" width="70" height="40" rx="3" class="box"/>
<rect x="596" y="96" width="70" height="40" rx="3" class="accent"/>
<rect x="668" y="96" width="70" height="40" rx="3" class="box"/>
</g>
<path d="M199,136 C199,190 343,190 343,154.5 L343,140" class="line dashed" marker-end="url(#m3c)"/>
<path d="M343,136 C343,190 415,190 415,154.5 L415,140" class="line dashed" marker-end="url(#m3c)"/>
<text x="20" y="216" class="small muted">free slots are chained in a list: allocating pops the head, freeing pushes it back;</text>
<text x="20" y="236" class="small muted">one mark bit per slot catches a slot freed twice</text>
</svg>
<figcaption>One size class: a span of pages cut into equal slots. Allocation and freeing take a constant time.</figcaption>
</figure>

When I started, ca's heap was wired to the memory system of Linux programs (`mmap` for pages, per-thread heaps), so the kernel needed its own. Instead of writing a second heap, the right fix was in ca: its heap became an engine, `ca::basic_heap`, with pluggable parts. The kernel heap is that same engine with three kernel pieces plugged in:

- **A page source**: where spans come from. Here, the frame allocator. Requests bigger than the largest size class skip the slots and get pages directly: up to 64 KiB as one buddy block, and beyond that as *kernel pages*, frames taken one at a time and mapped side by side in the kernel-buffer region, so a big buffer never needs physically contiguous memory.
- **A geometry**: the size classes (up to 2 KiB), with statistics and the double-free check always on. Freeing a block twice, freeing one that was never handed out, or freeing a misaligned pointer traps, in every build. Debug builds also fill freed blocks with a pattern, so code that uses memory after freeing it reads obvious garbage.
- **A binding**: which heap is "the current one". Here, a single heap for the machine, used with interrupts off, so even interrupt handlers can allocate.

The result is `os::heap_allocator`, another stateless allocator, and with it, **all of ca's containers work inside the kernel**. A directory in the in-memory file system is a `ca::map` from names to nodes. The ACPI interpreter's lists are `ca::dynamic_array`s. A program's memory reservations are kept in a `ca::map`, so finding room for a new one is a sorted lookup:

```cpp
# filename: kernel/fs/node.hpp
ca::dynamic_array<os::physical_address, os::heap_allocator> _pages{};
ca::map<os::node_name, os::node*, os::heap_allocator> _entries{};
```

### When every allocation can fail

Because allocation returns a `ca::result`, running out of memory is just another error that travels up to the caller. Here's how the kernel creates a thread. Every step allocates, so every step can fail, and each failure undoes the steps before it:

```cpp
# filename: kernel/sched/thread.cpp
ca::result<ca::inline_str<23U>> label = ca::inline_str<23U>::make(name);
if (!label) [[unlikely]]
	return label.propagate();
ca::result<ca::allocation> object = ca::allocate_n<os::thread>(os::heap_allocator{}, 1U);
if (!object) [[unlikely]]
	return object.propagate();
ca::result<ca::allocation> tls = os::heap_allocator{}.allocate(os::arch::tls_block_size(), os::arch::TLS_ALIGNMENT);
ca::result<os::kernel_stack> stack = tls ? os::allocate_kernel_stack() : ca::result<os::kernel_stack>{tls.propagate()};
if (!stack) [[unlikely]] {
	if (tls)
		os::heap_allocator{}.deallocate(*tls, os::arch::TLS_ALIGNMENT);
	ca::deallocate_n<os::thread>(os::heap_allocator{}, *object);
	return stack.propagate();
}
```

Line by line: make the thread's name (a string of at most 23 characters, stored inline, so it fails only if the name is too long), allocate the thread object, allocate its thread-local storage, allocate its kernel stack. If the stack fails, give back the storage and the object, then pass the error up. `[[unlikely]]` tells the compiler which branch is the rare one, so the common path stays fast.

It's longer than `new thread(...)`, but nothing is hidden: you can read this function and list every way it can fail.

<div class="keypoints">

In short

- The buddy allocator hands out blocks of 2<sup>k</sup> frames, splitting bigger blocks and merging freed ones with their buddy.
- The heap rounds small requests up to a size class and serves them from slots in spans of pages.
- Both follow ca's allocator interface, so every ca container works inside the kernel.
- Out of memory is an ordinary `ca::result` error that each caller handles.

</div>

## Programs' memory

### The kernel never trusts a program's pointer

When a program makes a system call like `read(fd, buffer, 100)`, `buffer` is an address in *the program's* address space. The program could pass anything: an address that isn't mapped, an address in the kernel's half, an address of read-only memory. If the kernel just wrote to it, a malicious program could make the kernel overwrite itself.

So the kernel never uses a program's pointer as a pointer. SMAP makes that a hardware rule (the kernel faults if it touches user pages without saying so), and two functions are the only way across:

```cpp
# filename: kernel/proc/process.hpp
[[nodiscard]] auto copy_from_user(os::process_memory& memory, void* to, ca::u64 from, ca::usz count) noexcept -> ca::result<void>;
[[nodiscard]] auto copy_to_user(os::process_memory& memory, ca::u64 to, const void* from, ca::usz count) noexcept -> ca::result<void>;
```

Notice the types: a program's address is a `ca::u64`, a plain number, not a pointer, so kernel code *can't* accidentally dereference it. The copies walk the program's page tables themselves, check that each page is mapped with the right permissions for ring 3, and copy through the direct map. A bad address gives a `bad_address` error (Linux's `EFAULT`) instead of a crashed kernel.

### Demand paging: memory on first touch

When a program asks for memory with `mmap` ("give me 100 MB"), the kernel doesn't allocate 100 MB. It only writes down a **reservation**: this range of addresses is valid, with these permissions. Nothing is mapped yet.

The first time the program touches a page in that range, the processor faults (nothing is mapped there). The kernel's fault handler sees the address is inside a reservation, takes a frame, fills it with zeros, maps it, and lets the instruction run again. The program never notices.

<figure class="diagram">
<svg viewBox="0 0 760 200" role="img" aria-label="Demand paging: mmap records a reservation; the first access faults; the kernel maps a zeroed frame and retries">
<defs><marker id="m3d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="10" y="40" width="160" height="70" rx="6" class="primary"/>
<text x="90" y="68" text-anchor="middle">mmap(100 MB)</text>
<text x="90" y="90" text-anchor="middle" class="small muted">a reservation only</text>
<path d="M170,75 L196,75" class="line" marker-end="url(#m3d)"/>
<rect x="200" y="40" width="160" height="70" rx="6" class="primary"/>
<text x="280" y="68" text-anchor="middle">p[5000] = 1</text>
<text x="280" y="90" text-anchor="middle" class="small muted">first touch</text>
<path d="M360,75 L386,75" class="line" marker-end="url(#m3d)"/>
<rect x="390" y="40" width="160" height="70" rx="6" class="accent"/>
<text x="470" y="68" text-anchor="middle">page fault</text>
<text x="470" y="90" text-anchor="middle" class="small muted">nothing mapped</text>
<path d="M550,75 L576,75" class="line" marker-end="url(#m3d)"/>
<rect x="580" y="40" width="170" height="70" rx="6" class="box"/>
<text x="665" y="64" text-anchor="middle" class="small">in a reservation?</text>
<text x="665" y="84" text-anchor="middle" class="small">zeroed frame, map it,</text>
<text x="665" y="102" text-anchor="middle" class="small">retry the instruction</text>
<path d="M665,110 C665,170 280,170 280,128.5 L280,114" class="line dashed" marker-end="url(#m3d)"/>
<text x="470" y="186" text-anchor="middle" class="small muted">the write runs again, and succeeds; only touched pages ever use memory</text>
</svg>
<figcaption>Demand paging: memory is promised at <code>mmap</code> and delivered on first use.</figcaption>
</figure>

Reservations are kept in a `ca::map` sorted by address, and each has a guard page on both sides. `mprotect` (change permissions), `mremap` (resize), `madvise` (hints, like "I don't need these pages anymore") and `brk` (the old-style heap) all work on reservations.

### fork without copying: copy-on-write

`fork` is the classic Unix way to create a process: it makes a copy of the calling process, which then continues in both copies. Copying all of a process's memory would be slow, and usually wasted, because the child very often replaces itself with another program right away (that's what a shell does to run a command).

So `fork` uses **copy-on-write**. The child gets its own page tables, but they point to the *same* frames as the parent's, and both sides' mappings are made read-only. Each shared frame's reference count goes up. As long as both only read, they share. The first time either one *writes*, the processor faults (the page is read-only), and the kernel copies that one frame, gives the writer its private copy, and makes it writable.

<figure class="diagram">
<svg viewBox="0 0 760 290" role="img" aria-label="Copy-on-write: after fork both processes point to one read-only frame with two references; a write gives the writer its own copy">
<defs><marker id="m3e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<text x="20" y="22" class="title">right after fork</text>
<rect x="20" y="40" width="130" height="40" rx="5" class="primary"/><text x="85" y="65" text-anchor="middle" class="small">parent page</text>
<rect x="20" y="110" width="130" height="40" rx="5" class="primary"/><text x="85" y="135" text-anchor="middle" class="small">child page</text>
<rect x="230" y="72" width="140" height="46" rx="5" class="accent"/><text x="300" y="92" text-anchor="middle" class="small">frame X</text><text x="300" y="110" text-anchor="middle" class="small muted">references: 2</text>
<path d="M150,60 L226,86" class="line" marker-end="url(#m3e)"/>
<path d="M150,130 L226,104" class="line" marker-end="url(#m3e)"/>
<text x="20" y="180" class="small">both mapped read-only</text>
<text x="420" y="22" class="title">after the child writes</text>
<rect x="420" y="40" width="130" height="40" rx="5" class="primary"/><text x="485" y="65" text-anchor="middle" class="small">parent page</text>
<rect x="420" y="110" width="130" height="40" rx="5" class="primary"/><text x="485" y="135" text-anchor="middle" class="small">child page</text>
<rect x="610" y="34" width="140" height="46" rx="5" class="accent"/><text x="680" y="54" text-anchor="middle" class="small">frame X</text><text x="680" y="72" text-anchor="middle" class="small muted">references: 1</text>
<rect x="610" y="110" width="140" height="46" rx="5" class="accent"/><text x="680" y="130" text-anchor="middle" class="small">frame Y (a copy)</text><text x="680" y="148" text-anchor="middle" class="small muted">references: 1</text>
<path d="M550,60 L606,58" class="line" marker-end="url(#m3e)"/>
<path d="M550,130 L606,132" class="line" marker-end="url(#m3e)"/>
<text x="420" y="180" class="small">the child's write faulted; the kernel copied X</text>
<text x="420" y="198" class="small">into Y and made it writable for the child</text>
<line x1="20" y1="220" x2="740" y2="220" class="grid"/>
<text x="20" y="248" class="small">When the parent writes later, frame X has only one reference left: no copy needed,</text>
<text x="20" y="268" class="small">the kernel just makes the parent's page writable again.</text>
</svg>
<figcaption>Copy-on-write: pages are shared until someone writes, and only the written page is copied.</figcaption>
</figure>

There's a subtle design choice here. Page-table entries have no bit meaning "this page is copy-on-write". Instead, in this kernel, a program's frame with more than one reference **is** shared, by definition. The truth lives in the reference count and nowhere else, so it can't drift out of sync with a flag. Two consequences follow:

- `mprotect` must never make such a page writable, even when the program asks for write access: the page has to stay read-only until the fault copies it.
- The kernel must "unshare" a page *before writing to it itself*. When a `read` system call fills a program's buffer, the kernel writes through the direct map, where the page's read-only protection doesn't apply. Without unsharing first, it would write straight into the frame the parent still uses.

Shared mappings, where two processes *want* to see the same memory (`MAP_SHARED`, or memory files created with `memfd`), are the exception: their frames belong to a file, carry a separate "shared" marker, and are never copied.

### When memory runs out

Copy-on-write makes `fork` cheap, but it moves out-of-memory errors to a strange place. A program can fault while writing to memory it already "has", because the copy needs a frame that doesn't exist. There's no system call to return an error from: the program was just executing an instruction.

Linux's answer is the **OOM killer** (for "out of memory"), and this kernel has a simple one. Every address space counts its mapped pages. When a program's fault (or a copy into a program's memory) finds no free frame, the kernel sends `SIGKILL` to the process with the most pages mapped, waits up to a second for it to exit and free its memory, and tries again. If the victim was some other process, the faulting one carries on as if nothing happened.

Allocations *inside the kernel* don't kill anybody: they return an `out_of_memory` error, which reaches the program as `ENOMEM` from its system call.

<div class="keypoints">

In short

- Programs' pointers are numbers to the kernel; it only crosses into their memory through checked copies.
- `mmap` only reserves; pages are delivered on first touch through a page fault.
- `fork` shares every page read-only and copies only the pages someone writes to.
- A frame with more than one reference is shared, which the kernel must respect even when it writes.
- If a fault can't get a frame, the process using the most memory is killed.

</div>

## How ca helped, and where it didn't

Plugging the kernel into ca's allocator interface took two small classes. From then on, I almost never wrote a data structure by hand: the frame free lists, the list of threads ready to run, the mount table, in-memory directories, process reservations and the ACPI namespace are all ca containers.

ca's strict checks helped too. Dereferencing an unchecked `ca::optional` or `ca::result` is a compile-time error, and a wrong access at run time traps. A few rules came out of working with that every day:

- Check every result or optional before `*` or `->`.
- Putting a value into an optional with `emplace` makes it "unchecked" again: use the reference that `emplace` returns instead of the optional.
- Two calls that return optionals return two different optionals: check the one you actually dereference.

What was missing: as described above, the heap originally couldn't take a different source of pages, and splitting it into an engine with pluggable parts was the fix, now in ca. One gap is still open: a *packed* struct (a struct with no padding between fields, which some hardware structures need) can't safely hold a `ca::array`, so those use plain C arrays.

## What's left

- Private file mappings are read whole when they're mapped; there's no cache of file pages for them.
- Pages changed through a shared mapping of an ext2 file only reach the disk at a `sync` or when the file is no longer used.
- The OOM killer doesn't reclaim page tables or kernel buffers.
- One CPU only: there's no **TLB shootdown**, the mechanism that tells other CPUs to forget a mapping, because there are no other CPUs.

Next: the timer, interrupts, switching between threads, and a bug in the idle loop that made every disk read take a millisecond.
