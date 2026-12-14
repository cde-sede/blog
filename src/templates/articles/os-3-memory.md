# Memory that ca can allocate from

*Part 3 of a series on writing an x86-64 operating system from scratch in C++ on ca, my standard-library-free C++ library.*

When the boot loader jumps to the kernel, the first gigabyte of physical memory is mapped three times with 2 MiB pages, and that's all. There's no heap, so no `ca::map`, no `ca::dynamic_array`, no string longer than what fits inline. Most of ca is out of reach until the kernel can answer one question: *where do I get memory from?*

This article is about answering it in a way ca can use directly, so that the rest of the kernel can be written with the same containers as any user program.

## The address space

First, the layout. The kernel builds its own page tables early in `os_main`, replacing the loader's, and it uses the top half of the 48-bit address space like this:

| Address | What lives there |
|---|---|
| `0xffff800000000000` | the direct map: all of physical RAM, mapped linearly |
| `0xffffc00000000000` | device windows (MMIO registers, framebuffers) |
| `0xffffe00000000000` | kernel stacks: 64 KiB slots, 32 KiB mapped, the rest a guard |
| a 1 TiB region | *kernel buffers*: scattered frames mapped as one contiguous range |
| `0xffffffff80100000` | the kernel image, each section with its own permissions |
| `0xffffffffc0000000` | loadable kernel modules (768 MiB) |

The **direct map** is the workhorse. Converting a physical address to a pointer is an addition, so the kernel never has to map a page temporarily to touch it. Page tables, frame contents and DMA buffers are all reached through it.

The kernel image isn't one big writable blob: text is read-only and executable, rodata read-only, data writable and non-executable. NX, SMEP (the kernel can't execute user pages) and SMAP (the kernel can't *read* user pages either, unless it says so) are all turned on. Kernel stacks have unmapped guard pages below them, so an overflow faults immediately instead of silently corrupting the next stack. Double faults, NMIs and machine checks run on their own stacks (the TSS's IST), so even a stack overflow in the kernel produces a readable report.

I tested each of these protections the adversarial way: copy `main.cpp` to a scratch directory, inject code that deliberately overflows a stack, executes a user page or dereferences a user pointer, link it with the rest of the kernel, write it into a copy of the disk image and boot it. A protection only counts once a test proves it fires.

## Frames: a buddy allocator

Physical memory is handed out in 4 KiB frames by a classic **buddy allocator**. A block of order *k* is 2<sup>k</sup> contiguous frames, aligned to its size. Orders go from 0 (one page) to 10 (4 MiB). To allocate, take the first non-empty free list at or above the order you want and split the block in halves until it's the right size. To free, merge the block with its *buddy* (the other half of the next order up) for as long as the buddy is free.

Each frame has a small descriptor, which is also the free list's link:

```cpp
# filename: kernel/memory/physical_memory.hpp
struct frame final : public ca::list_link<os::frame, os::free_list_tag> {
		using self = os::frame;
		os::frame_state _state{os::frame_state::reserved};
		ca::u8 _order{0U};
		ca::u32 _references{0U};
}; // struct frame
```

The free lists are `ca::intrusive_list`s. An intrusive list doesn't allocate (the link is inside the element), which is exactly what you want in the allocator that everything else will allocate from. It also traps if you link an element that's already linked, so a frame freed twice stops the kernel on the spot instead of corrupting a free list.

The `_references` count is for later: copy-on-write `fork` and shared mappings both put one frame in several address spaces.

## Speaking ca's allocator language

Here's the part that makes the rest of the kernel pleasant. ca doesn't have a global `operator new`. Every container takes an allocator type, and an allocator is anything with this shape:

```cpp
auto allocate(ca::usz size, ca::usz alignment) -> ca::result<ca::allocation>;
auto deallocate(ca::allocation block, ca::usz alignment) -> void;
static constexpr bool STATELESS = true;   // for allocators with no state of their own
```

So the frame allocator is simply that:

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

It rounds the size up to a power-of-two number of pages and returns a direct-map pointer. Because it's stateless (an empty object), a container holding one costs nothing extra.

## The heap

Pages are too coarse for most kernel objects. A thread descriptor, a node of the file tree or an ARP entry is tens or hundreds of bytes. The kernel needs a small-object heap.

Here's where ca paid off. ca's heap is split into an engine, `ca::basic_heap`, and the pieces that tie it to a platform: where pages come from, how size classes are laid out, and how the heap finds "the current heap" (per thread in user programs). The kernel heap is that same engine with kernel parts plugged in:

- **A page source** (`os::heap_pages`): spans from the frame allocator. Blocks above 64 KiB come from *kernel pages* instead: frames taken one at a time and mapped as one virtual range in the 1 TiB kernel-buffer region, so a big allocation never needs physically contiguous memory.
- **A geometry**: spans aligned to their size (which buddy blocks are anyway), size classes up to 2 KiB, statistics and the double-free check always on. Freeing a block twice, freeing one that was never handed out, or freeing a misaligned pointer traps in every build, not only debug.
- **A binding**: one heap for the machine, used with interrupts off, so interrupt handlers can allocate too. With SMP, this becomes one heap per CPU.

Small allocations and frees are O(1): interrupts off, a free-list pop or push, a mark bit. Debug builds also poison freed blocks.

The result is `os::heap_allocator`, another stateless allocator, and with it ca's whole collection layer works in ring 0. A tmpfs directory is a `ca::map` from names to nodes. The AML interpreter's packages are `ca::dynamic_array`s. Process reservations are a `ca::map` so finding the free range for `mmap` is a floor/ceiling lookup:

```cpp
# filename: kernel/fs/node.hpp
ca::dynamic_array<os::physical_address, os::heap_allocator> _pages{};
ca::map<os::node_name, os::node*, os::heap_allocator> _entries{};
```

And because allocation returns a `ca::result`, running out of memory is just another error that propagates. Here's how a kernel thread gets created; every step can fail, and every failure undoes the steps before it:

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

It's more verbose than `new thread(...)`, but nothing in it is hidden. I can read this function and know every way it can fail.

## User memory: the kernel never touches it directly

SMAP makes a rule enforceable: the kernel never dereferences a pointer that came from user space. A system call that receives a buffer goes through two functions:

```cpp
# filename: kernel/proc/process.hpp
[[nodiscard]] auto copy_from_user(os::process_memory& memory, void* to, ca::u64 from, ca::usz count) noexcept -> ca::result<void>;
[[nodiscard]] auto copy_to_user(os::process_memory& memory, ca::u64 to, const void* from, ca::usz count) noexcept -> ca::result<void>;
```

Note the types: a user address is a `ca::u64`, not a pointer, so you can't accidentally dereference it. The copies walk the process's page tables, fault pages in when a reservation allows it, and go through the direct map. An address that isn't readable or writable from ring 3 gives `bad_address` (Linux's `EFAULT`) instead of crashing the kernel.

## Processes: lazy pages and copy-on-write

User memory is demand-paged. `mmap` only records a *reservation* (first fit from a base address, with a guard page on each side, in a `ca::map`), and the page fault handler maps a zeroed frame the first time a page is touched. `mprotect`, `mremap`, `madvise` and `brk` all work on reservations.

`fork` is copy-on-write. The child's page tables are built at fork time, but its pages point to the parent's frames, both mapped read-only, and each frame's reference count goes up. The first write on either side faults, and the handler copies the frame if someone else still references it, or just makes it writable again if not.

There's a subtlety here. There's no page table bit that says "this page is copy-on-write". Instead, a user frame with more than one reference *is* shared. Two consequences follow. `mprotect` must never make such a page writable, even if the process asks for write access. And the kernel itself must "unshare" a page before writing to it through the direct map (when a `read` system call fills a user buffer, for example). Otherwise the kernel would write into the frame the parent still uses, behind the CPU's protection.

Shared mappings (`MAP_SHARED`, `memfd`) are the exception: their frames belong to a file, are mapped with a separate "shared" bit, and are never copied.

## When memory runs out

Copy-on-write makes `fork` cheap, but it moves the failure to a strange place: a write to memory you already "have" may need a frame that doesn't exist. Linux answers that with the OOM killer, and so does this kernel, in a simple form. Every address space counts its mapped pages. When a user fault or a copy to user memory finds no free frame, the kernel sends `SIGKILL` to the process with the most pages mapped, waits up to a second for it to exit, and retries. If the victim was someone else, the faulting process carries on as if nothing happened.

Kernel allocations are different: they don't kill anyone. A failed allocation in the kernel returns `out_of_memory` to its caller, which hands it back to user space as `ENOMEM`.

## How ca helped, and where it didn't

The good part: plugging the kernel into ca's allocator interface took two small classes, and from then on I almost never wrote a data structure by hand. The frame free lists, the run queue, the mount list, tmpfs directories, process reservations, the AML namespace: they're all ca containers.

ca's checked access helped too. Dereferencing a `ca::optional` or a `ca::result` without checking it is a compile-time error, and an access that's still wrong at run time traps. A few rules came out of that:

- Check every result or optional before `*` or `->`.
- Emplacing into an optional *unchecks* it: use the reference that `emplace` returns.
- Two calls returning optionals return two different optionals: check the one you dereference.

The less good part: when I started, ca's heap was hard-wired to its `mmap` page allocator and to thread keys, so the kernel needed a slab heap of its own. What it lacked was a way to plug in a page source, and `ca::basic_heap`, the engine with pluggable parts that the kernel heap now uses, is the result. One gap is still open here: a packed struct can't hold a `ca::array` safely, which is why the TSS uses plain arrays.

## What's left

Private file mappings are read whole at `mmap` time: there's no page cache for them. ext2 only caches pages that are mapped shared. Pages changed through a shared ext2 mapping only reach the disk at a `sync` or when the file's last reference goes away. The OOM killer doesn't reclaim page tables or kernel buffers. And everything assumes one CPU: there's no TLB shootdown, because there's no other CPU to shoot down.

Next time: the scheduler, interrupts, and a bug in the idle loop that made every disk read take a millisecond.
