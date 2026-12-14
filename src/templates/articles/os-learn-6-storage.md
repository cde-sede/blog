# From disk sectors to files

*Part 6 of **Building an operating system, explained**, a series on writing an x86-64 operating system from scratch in C++.*

A disk knows nothing about files. It's a long row of numbered blocks, and all it can do is "read block 1,234,567" and "write block 1,234,567". Names, folders, permissions, the size of a file, the fact that your document is still there tomorrow: all of that is built by the operating system, in layers.

For its first month, this system had no disk at all. The boot loader brought a small archive of files (the initrd, part 2), the kernel unpacked it into memory, and everything you changed vanished at power off. This part follows the road from there to a real root file system on a disk, one layer at a time: drivers, the interrupt routing they need (which turned out to need a bytecode interpreter), a cache, the layer that makes many file systems look like one tree, and ext2, the file system itself, which the kernel loads as a plug-in while it runs.

## The layers, from your program to the disk

Here's what sits between a program calling `read` on a file and the disk's electronics:

<figure class="diagram">
<svg viewBox="0 0 760 450" role="img" aria-label="The storage stack: program, system call, virtual file system, a file system, block cache, partition, driver, controller and disk">
<defs><marker id="m6a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="150" y="10" width="300" height="40" rx="6" class="primary"/><text x="300" y="35" text-anchor="middle">program: read(fd, buf, 4096)</text>
<text x="470" y="35" class="small muted">ring 3</text>
<line x1="20" y1="62" x2="740" y2="62" class="line dashed"/>
<rect x="150" y="74" width="300" height="40" rx="6" class="accent"/><text x="300" y="99" text-anchor="middle">VFS: which file system?</text>
<text x="470" y="92" class="small">paths, mounts, permissions,</text>
<text x="470" y="108" class="small">the same for every file system</text>
<rect x="150" y="124" width="300" height="40" rx="6" class="accent"/><text x="300" y="149" text-anchor="middle">file system: ext2</text>
<text x="470" y="142" class="small">which blocks hold byte 0</text>
<text x="470" y="158" class="small">to 4095 of this file?</text>
<rect x="150" y="174" width="300" height="40" rx="6" class="accent"/><text x="300" y="199" text-anchor="middle">block cache</text>
<text x="470" y="192" class="small">already in memory?</text>
<text x="470" y="208" class="small">then no disk access at all</text>
<rect x="150" y="224" width="300" height="40" rx="6" class="accent"/><text x="300" y="249" text-anchor="middle">partition</text>
<text x="470" y="249" class="small">block 10 of "root" = sector 1,050,000</text>
<rect x="150" y="274" width="300" height="40" rx="6" class="accent"/><text x="300" y="299" text-anchor="middle">driver: virtio-blk</text>
<text x="470" y="292" class="small">builds a request the controller</text>
<text x="470" y="308" class="small">understands, sleeps until done</text>
<line x1="20" y1="326" x2="740" y2="326" class="line dashed"/>
<text x="20" y="318" class="small muted">kernel</text>
<text x="20" y="344" class="small muted">hardware</text>
<rect x="150" y="338" width="300" height="40" rx="6" class="box"/><text x="300" y="363" text-anchor="middle">disk controller</text>
<text x="470" y="363" class="small">copies data straight into RAM (DMA)</text>
<rect x="150" y="388" width="300" height="40" rx="6" class="box"/><text x="300" y="413" text-anchor="middle">the disk: sectors of 512 bytes</text>
<path d="M120,30 L120,408" class="line" marker-end="url(#m6a)"/>
</svg>
<figcaption>Each layer only talks to the one below it. The rest of this part goes through them from the bottom up.</figcaption>
</figure>

## Drivers: talking to disk controllers

A program never talks to a disk, and neither does most of the kernel. It talks to a **disk controller**, a chip (or, in a virtual machine, an emulated device) that accepts commands like "read 8 sectors starting at sector 2048 into this memory address". A **driver** is the kernel code that knows one kind of controller's language.

### DMA: the controller does the copying

The oldest way to move data is for the processor to read it from the controller one word at a time, called **PIO** (programmed input/output). It works, but the processor does nothing else meanwhile. Modern controllers use **DMA** (direct memory access): the driver tells the controller where in physical memory the data should go, and the controller writes it there by itself, then raises an interrupt when it's done. The processor is free for other threads the whole time.

<figure class="diagram">
<svg viewBox="0 0 760 210" role="img" aria-label="PIO versus DMA: with PIO the CPU copies every word; with DMA the controller writes into RAM itself and interrupts when finished">
<defs><marker id="m6b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker><marker id="m6c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head accent-head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<text x="190" y="22" text-anchor="middle" class="title">PIO</text>
<rect x="20" y="40" width="110" height="50" rx="6" class="box"/><text x="75" y="70" text-anchor="middle">controller</text>
<rect x="135" y="120" width="110" height="50" rx="6" class="accent"/><text x="190" y="150" text-anchor="middle">CPU</text>
<rect x="250" y="40" width="110" height="50" rx="6" class="box"/><text x="305" y="70" text-anchor="middle">RAM</text>
<path d="M90,90 L160,118" class="line accent-line" marker-end="url(#m6c)"/>
<path d="M220,118 L290,90" class="line accent-line" marker-end="url(#m6c)"/>
<text x="190" y="196" text-anchor="middle" class="small">the CPU moves every word, and does nothing else</text>
<text x="570" y="22" text-anchor="middle" class="title">DMA</text>
<rect x="400" y="40" width="110" height="50" rx="6" class="box"/><text x="455" y="70" text-anchor="middle">controller</text>
<rect x="630" y="40" width="110" height="50" rx="6" class="box"/><text x="685" y="70" text-anchor="middle">RAM</text>
<rect x="515" y="120" width="110" height="50" rx="6" class="primary"/><text x="570" y="150" text-anchor="middle">CPU</text>
<path d="M510,65 L626,65" class="line accent-line" marker-end="url(#m6c)"/>
<path d="M480,90 L540,118" class="line dashed" marker-end="url(#m6b)"/>
<text x="570" y="196" text-anchor="middle" class="small">the controller writes RAM itself, then interrupts</text>
</svg>
<figcaption>With DMA, data flows from the controller to memory without passing through the processor.</figcaption>
</figure>

The kernel has three drivers, because QEMU's virtual machines can present different controllers and I wanted the system to boot on all of them:

- **ATA** (also called IDE), the old PC disk interface: both channels are probed, with DMA when the controller supports it and PIO for odd cases.
- **AHCI**, the standard interface for SATA disks: a list of up to 8 commands per port that the controller works through, and interrupts delivered as messages (MSI).
- **virtio-blk**, a disk designed for virtual machines: one queue with 8 request slots so several threads can have requests in flight, and the caller's buffer described to the device page by page, so the data lands in place with no extra copy. This is what the system normally boots from.

All three sit behind the same small interface: read blocks, write blocks, flush (make sure written data has really reached the disk). The caller sleeps on a wait queue (part 4) until the transfer completes.

On top of the drivers, **partition tables** split a disk into regions: the old MBR format, and GPT (part 2) with its checksums and backup copy at the end of the disk. Each partition becomes a block device of its own, with an entry in `/dev`, the directory where the kernel shows devices as files.

## Interrupts needed an interpreter

Drivers need interrupts (the controller's "I'm done"), and on the PCI bus that's harder than it sounds.

Modern devices can use **MSI**: they signal an interrupt by writing a small message to a special memory address that the APIC listens to. Simple. But many devices, especially in virtual machines, use the older way: four physical wires per slot, called **INTA# to INTD#**. Where those wires end up on the I/O APIC (part 4) depends on how the *motherboard* is wired, and that differs from one machine to another.

<figure class="diagram">
<svg viewBox="0 0 760 260" role="img" aria-label="PCI interrupt routing: each slot's INTA to INTD pins are wired by the motherboard to I/O APIC inputs; only the firmware's _PRT method describes the wiring">
<rect x="20" y="30" width="130" height="50" rx="6" class="primary"/><text x="85" y="52" text-anchor="middle" class="small">slot 3: disk</text><text x="85" y="70" text-anchor="middle" class="small muted">uses INTA#</text>
<rect x="20" y="100" width="130" height="50" rx="6" class="primary"/><text x="85" y="122" text-anchor="middle" class="small">slot 4: network</text><text x="85" y="140" text-anchor="middle" class="small muted">uses INTA#</text>
<rect x="20" y="170" width="130" height="50" rx="6" class="primary"/><text x="85" y="192" text-anchor="middle" class="small">slot 5: display</text><text x="85" y="210" text-anchor="middle" class="small muted">uses INTA#</text>
<rect x="240" y="20" width="250" height="210" rx="10" class="empty"/>
<text x="365" y="44" text-anchor="middle" class="small muted">motherboard wiring</text>
<text x="365" y="62" text-anchor="middle" class="small muted">(rotated per slot)</text>
<path d="M150,55 C220,55 300,90 560,90" class="line"/>
<path d="M150,125 C220,125 300,130 560,130" class="line"/>
<path d="M150,195 C220,195 300,170 560,170" class="line"/>
<rect x="560" y="70" width="180" height="120" rx="6" class="accent"/>
<text x="650" y="62" text-anchor="middle" class="small">I/O APIC inputs</text>
<text x="580" y="95" class="small mono">input 11</text>
<text x="580" y="135" class="small mono">input 10</text>
<text x="580" y="175" class="small mono">input 11</text>
<text x="380" y="252" text-anchor="middle" class="small">the same pin on three slots lands on different inputs; the firmware's _PRT method says where</text>
</svg>
<figcaption>Interrupt routing: which wire reaches which input is a property of the motherboard. The input numbers here are only an example.</figcaption>
</figure>

The only place that wiring is described is the firmware's **ACPI** tables. ACPI (Advanced Configuration and Power Interface) is how the firmware describes the machine to the operating system: what devices exist, how to power them on and off, how interrupts are routed. The description isn't plain data. The main table, the **DSDT**, is a program in a bytecode language called **AML**, with variables, methods, loops, packages and access to hardware registers. To get the routing, the kernel has to *run* a method called `_PRT` ("PCI routing table") and read what it returns.

Many hobby kernels skip this, and trust an "interrupt line" number the BIOS leaves in each device's configuration. That number describes the old PIC's view of things, which stops being right once you use the I/O APIC. So I wrote an **AML interpreter**.

It executes straight from the bytecode: methods with local variables and arguments, `If`/`Else`/`While`, packages (AML's lists), buffers, string conversions, and "fields" that read and write system memory, I/O ports and PCI configuration space. At boot, the kernel loads the DSDT (and its companion tables) into a **namespace**, a tree of named objects, and runs each device's initialization method. Then, for each PCI bridge, it evaluates `_PRT` and builds the routing.

The ACPI code is about 3,500 lines, and loading the namespace takes roughly 20 ms of boot time. It turned out useful elsewhere too: powering off properly means evaluating two ACPI objects (one prepares the machine for sleep, the other gives the code for "off") and writing that code into a power-management register, all through the same interpreter. The kernel shell's `acpi` command evaluates any ACPI name and prints the result, which made debugging much nicer than staring at hex dumps.

<div class="keypoints">

In short

- Drivers speak each controller's language; DMA lets the controller fill memory by itself.
- Three drivers (ATA, AHCI, virtio-blk) hide behind one read/write/flush interface; partitions become devices of their own.
- Finding a device's interrupt means running the firmware's AML bytecode, so the kernel has an AML interpreter.

</div>

## The block cache

Disks are slow compared with memory, and programs read the same data again and again (the same directory, the same executable). So file systems don't talk to drivers directly. They go through a **block cache**: a set of blocks kept in memory, one cache per device. A read that finds its block in the cache costs no disk access at all.

All of a cache's memory is reserved when it's opened, so the cache can never fail to allocate in the middle of a file system operation (imagine running out of memory halfway through a rename).

### Pins

The cache's central idea is a **pin**. Asking for a block returns a handle that keeps the block **pinned**: while you hold it, the block can't be evicted (thrown out of memory to make room for another) or moved.

```cpp
# filename: kernel/fs/block_cache.hpp
[[nodiscard]] auto read_block(os::block_cache& cache, ca::u64 number) noexcept -> ca::result<os::cached_block>;
[[nodiscard]] auto zeroed_block(os::block_cache& cache, ca::u64 number) noexcept -> ca::result<os::cached_block>;
[[nodiscard]] auto sync_block_cache(os::block_cache& cache) noexcept -> ca::result<void>;
```

An `os::cached_block` can be moved but not copied, and releases its pin when it's destroyed, so a pin can't be forgotten. `zeroed_block` gives a block whose old contents don't matter (a newly allocated one), which saves reading it from the disk first.

### Reading and writing back

<figure class="diagram">
<svg viewBox="0 0 760 290" role="img" aria-label="Block cache: concurrent readers of a missing block share one disk read; dirty blocks are written back on sync, every five seconds, or on eviction, through a bounce copy">
<defs><marker id="m6d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<text x="20" y="22" class="title">four threads want block 812, not cached</text>
<rect x="20" y="36" width="90" height="34" rx="5" class="primary"/><text x="65" y="58" text-anchor="middle" class="small">thread 1</text>
<rect x="20" y="76" width="90" height="34" rx="5" class="primary"/><text x="65" y="98" text-anchor="middle" class="small">thread 2</text>
<rect x="20" y="116" width="90" height="34" rx="5" class="primary"/><text x="65" y="138" text-anchor="middle" class="small">thread 3</text>
<rect x="20" y="156" width="90" height="34" rx="5" class="primary"/><text x="65" y="178" text-anchor="middle" class="small">thread 4</text>
<path d="M110,53 L196,104" class="line" marker-end="url(#m6d)"/>
<path d="M110,93 L196,108" class="line" marker-end="url(#m6d)"/>
<path d="M110,133 L196,116" class="line" marker-end="url(#m6d)"/>
<path d="M110,173 L196,122" class="line" marker-end="url(#m6d)"/>
<rect x="200" y="88" width="130" height="50" rx="6" class="accent"/><text x="265" y="110" text-anchor="middle" class="small">block 812</text><text x="265" y="128" text-anchor="middle" class="small muted">being read</text>
<path d="M330,113 L386,113" class="line" marker-end="url(#m6d)"/>
<rect x="390" y="88" width="110" height="50" rx="6" class="box"/><text x="445" y="118" text-anchor="middle" class="small">disk</text>
<text x="265" y="166" text-anchor="middle" class="small">one request; all four</text>
<text x="265" y="184" text-anchor="middle" class="small">wait for the same answer</text>
<line x1="530" y1="20" x2="530" y2="200" class="grid"/>
<text x="550" y="22" class="title">writing back</text>
<text x="550" y="48" class="small">a changed ("dirty") block</text>
<text x="550" y="66" class="small">goes to the disk:</text>
<text x="560" y="92" class="small">- on sync / fsync</text>
<text x="560" y="112" class="small">- every 5 seconds</text>
<text x="560" y="132" class="small">- when eviction needs</text>
<text x="572" y="150" class="small">a clean block</text>
<line x1="20" y1="214" x2="740" y2="214" class="grid"/>
<text x="20" y="242" class="small">Each write-back first copies the block, with interrupts off, into a separate page, and writes the copy:</text>
<text x="20" y="264" class="small">a block being changed while it's written can't reach the disk half old, half new.</text>
</svg>
<figcaption>Two properties of the cache: shared reads, and write-backs that can't be torn.</figcaption>
</figure>

Three behaviours took a few iterations to get right:

- **Concurrent readers share one read.** If four threads ask for the same missing block, one disk request goes out and all four wait for it. If the read fails, nothing is left behind in the cache.
- **Write-back.** A changed block is marked *dirty* and stays in memory. It's written to the disk when someone asks (`sync`), every 5 seconds from a background thread, or when the cache needs to evict a block and none is clean. Writing later is faster (many changes to the same block become one write), at a price we'll come back to.
- **No torn writes.** A block can be modified while it's being written out. So each write-back first copies the block into a separate page, with interrupts off, and writes the copy. The disk gets either the old version or the new one, never a mix.

The kernel's boot checks test the cache against a fake in-memory "counting disk", which counts every request: hits, one read shared by four threads, write-back, eviction, waiting when every block is pinned, and failures.

## One tree, many file systems

On Unix-like systems, there's one tree of files starting at `/`, but different parts of it can live on different file systems: your home on one partition, `/proc` generated by the kernel on the fly, `/tmp` in memory. Attaching a file system at a directory is **mounting** it there, and the directory is its **mount point**.

<figure class="diagram">
<svg viewBox="0 0 760 232" role="img" aria-label="Mount tree: root on ext2, with dev, tmp on tmpfs, proc on proc, usr on read-only ext2, var and a home partition on ext2">
<defs><marker id="m6e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="300" y="14" width="160" height="50" rx="6" class="accent"/><text x="380" y="36" text-anchor="middle" class="mono">/</text><text x="380" y="54" text-anchor="middle" class="small">ext2, partition "root"</text>
<rect x="10" y="130" width="110" height="50" rx="6" class="primary"/><text x="65" y="152" text-anchor="middle" class="mono">/dev</text><text x="65" y="170" text-anchor="middle" class="small">tmpfs</text>
<rect x="135" y="130" width="110" height="50" rx="6" class="primary"/><text x="190" y="152" text-anchor="middle" class="mono">/proc</text><text x="190" y="170" text-anchor="middle" class="small">proc</text>
<rect x="260" y="130" width="110" height="50" rx="6" class="primary"/><text x="315" y="152" text-anchor="middle" class="mono">/tmp</text><text x="315" y="170" text-anchor="middle" class="small">tmpfs</text>
<rect x="385" y="130" width="120" height="50" rx="6" class="accent"/><text x="445" y="152" text-anchor="middle" class="mono">/usr</text><text x="445" y="170" text-anchor="middle" class="small">ext2, read-only</text>
<rect x="520" y="130" width="100" height="50" rx="6" class="accent"/><text x="570" y="152" text-anchor="middle" class="mono">/var</text><text x="570" y="170" text-anchor="middle" class="small">ext2</text>
<rect x="635" y="130" width="115" height="50" rx="6" class="accent"/><text x="692" y="152" text-anchor="middle" class="mono">/home/ann</text><text x="692" y="170" text-anchor="middle" class="small">ext2, synced</text>
<path d="M330,64 L75,126" class="line" marker-end="url(#m6e)"/>
<path d="M350,64 L195,126" class="line" marker-end="url(#m6e)"/>
<path d="M370,64 L318,126" class="line" marker-end="url(#m6e)"/>
<path d="M390,64 L442,126" class="line" marker-end="url(#m6e)"/>
<path d="M410,64 L566,126" class="line" marker-end="url(#m6e)"/>
<path d="M430,64 L688,126" class="line" marker-end="url(#m6e)"/>
<text x="380" y="216" text-anchor="middle" class="small">programs see one tree; the VFS knows which file system serves each part</text>
</svg>
<figcaption>The system's tree once it's running: six file systems, three kinds, one set of paths.</figcaption>
</figure>

The layer that makes this work is the **VFS** (virtual file system). It does everything that's the same for all file systems, and asks the right file system for the rest. The "rest" is an **operations table**, a list of function pointers that each file system fills in:

```cpp
# filename: kernel/fs/file_system.hpp
struct file_system_operations final {
		auto (*_look_up)(os::node& directory, ca::sv::str name) noexcept -> ca::result<os::node*>;
		auto (*_create)(os::node& directory, ca::sv::str name, os::node_kind kind, ca::u32 mode) noexcept -> ca::result<os::node*>;
		auto (*_remove)(os::node& directory, ca::sv::str name, os::node& child) noexcept -> ca::result<void>;
		auto (*_link)(os::node& directory, ca::sv::str name, os::node& node) noexcept -> ca::result<void>;
		auto (*_rename)(os::node& from, ca::sv::str from_name, os::node& to, ca::sv::str to_name, os::node& node, os::node* replaced) noexcept -> ca::result<void>;
		auto (*_read)(os::node& node, ca::u64 offset, ca::span<ca::byte> into) noexcept -> ca::result<ca::usz>;
		auto (*_write)(os::node& node, ca::u64 offset, ca::span<const ca::byte> bytes) noexcept -> ca::result<ca::usz>;
		auto (*_resize)(os::node& node, ca::u64 size) noexcept -> ca::result<void>;
		auto (*_entry_at)(os::node& directory, ca::usz index) noexcept -> ca::optional<os::directory_entry>;
		/* ... empty, allocated, forget, update, measure, sync, unmount ... */
		auto (*_page)(os::node& node, ca::u64 index) noexcept -> ca::result<os::physical_address>;
}; // struct file_system_operations
```

A **node** is the kernel's object for one file or directory (Unix calls it an *inode*). The table answers questions like "in this directory, what's called `notes.txt`?" (`_look_up`), "read 4096 bytes of this file from offset 8192" (`_read`), or "rename this". Every operation returns a `ca::result`, so "the disk failed in the middle of a rename" travels back to the system call as an ordinary error.

The VFS does the shared work:

- **Walking paths**: `/home/ann/notes.txt` is split at the slashes, and each name is looked up in the previous directory, crossing into a mounted file system at a mount point, and back out of it on `..`.
- **Symbolic links**, files that contain another path: followed at most 40 times, then the error `ELOOP`, so a loop of links can't hang the kernel.
- **Reference counting**: a node stays in memory while something uses it, and the file system may forget it afterwards.
- **The checks**: you can't rename across file systems (`EXDEV`), remove a mount point (`EBUSY`), write on a read-only mount (`EROFS`), or walk through a directory you have no permission to search.

Two file systems are built into the kernel. **tmpfs** keeps everything in memory: pages per file, and a `ca::map` per directory. It serves `/dev`, `/tmp`, and the initrd's tree at boot. **proc** shows the kernel's state as text generated when you read it, with its own names and formats (`/proc/processes`, `/proc/memory`, `/proc/mounts`, a directory per process). Text is generated once when a read starts at the beginning, and kept, so a program reading it in small pieces sees one consistent moment.

<div class="keypoints">

In short

- The block cache keeps disk blocks in memory, pinned while in use, and writes changes back later.
- The VFS joins many file systems into one tree, and handles paths, links, references and permission checks for all of them.
- Each file system only fills in an operations table: look up, create, read, write, rename...

</div>

## ext2: how files are laid out on a disk

Now the file system that actually puts files on a disk. **ext2** ("second extended file system") was Linux's standard file system in the 1990s. It's simple enough to implement from its specification, and Linux's tools can still create and check it, which makes it ideal to test against.

### Inodes and blocks

ext2 divides its partition into **blocks** (1 to 4 KiB), and groups the blocks into **block groups**. Each group has the same structure:

<figure class="diagram">
<svg viewBox="0 0 760 330" role="img" aria-label="ext2 layout: superblock, then block groups each with bitmaps, an inode table and data blocks; an inode points to data blocks directly and through indirect blocks">
<defs><marker id="m6f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="10" y="20" width="90" height="50" rx="4" class="accent"/><text x="55" y="42" text-anchor="middle" class="small">super-</text><text x="55" y="60" text-anchor="middle" class="small">block</text>
<rect x="100" y="20" width="80" height="50" rx="4" class="box"/><text x="140" y="42" text-anchor="middle" class="small">block</text><text x="140" y="60" text-anchor="middle" class="small">bitmap</text>
<rect x="180" y="20" width="80" height="50" rx="4" class="box"/><text x="220" y="42" text-anchor="middle" class="small">inode</text><text x="220" y="60" text-anchor="middle" class="small">bitmap</text>
<rect x="260" y="20" width="130" height="50" rx="4" class="primary"/><text x="325" y="50" text-anchor="middle" class="small">inode table</text>
<rect x="390" y="20" width="230" height="50" rx="4" class="box"/><text x="505" y="50" text-anchor="middle" class="small">data blocks</text>
<rect x="620" y="20" width="130" height="50" rx="4" class="empty"/><text x="685" y="50" text-anchor="middle" class="small muted">next group...</text>
<text x="370" y="96" class="small muted">one block group; the superblock holds sizes, counts, label</text>
<path d="M325,70 L170,128" class="line" marker-end="url(#m6f)"/>
<rect x="20" y="132" width="250" height="186" rx="6" class="primary"/>
<text x="145" y="154" text-anchor="middle" class="title">one inode (one file)</text>
<text x="34" y="178" class="small">type, permissions, owner</text>
<text x="34" y="198" class="small">size, times, link count</text>
<rect x="34" y="208" width="222" height="24" rx="3" class="box"/><text x="145" y="225" text-anchor="middle" class="small">12 direct block numbers</text>
<rect x="34" y="236" width="222" height="24" rx="3" class="box"/><text x="145" y="253" text-anchor="middle" class="small">1 indirect</text>
<rect x="34" y="264" width="222" height="24" rx="3" class="box"/><text x="145" y="281" text-anchor="middle" class="small">1 double indirect</text>
<rect x="34" y="292" width="222" height="24" rx="3" class="box"/><text x="145" y="309" text-anchor="middle" class="small">1 triple indirect</text>
<rect x="340" y="140" width="120" height="30" rx="3" class="accent"/><text x="400" y="160" text-anchor="middle" class="small">data</text>
<path d="M256,220 L336,156" class="line" marker-end="url(#m6f)"/>
<rect x="340" y="210" width="120" height="40" rx="3" class="box"/><text x="400" y="228" text-anchor="middle" class="small">block of</text><text x="400" y="244" text-anchor="middle" class="small">block numbers</text>
<path d="M256,248 L336,232" class="line" marker-end="url(#m6f)"/>
<rect x="530" y="200" width="100" height="30" rx="3" class="accent"/><text x="580" y="220" text-anchor="middle" class="small">data</text>
<rect x="530" y="236" width="100" height="30" rx="3" class="accent"/><text x="580" y="256" text-anchor="middle" class="small">data</text>
<path d="M460,226 L526,214" class="line" marker-end="url(#m6f)"/>
<path d="M460,234 L526,250" class="line" marker-end="url(#m6f)"/>
<text x="490" y="300" class="small">each extra level multiplies the reach:</text>
<text x="490" y="318" class="small">a 4 KiB block holds 1024 block numbers</text>
</svg>
<figcaption>ext2 on disk: groups of blocks, and an inode that finds a file's data through direct and indirect block numbers.</figcaption>
</figure>

- The **superblock**, at the start, describes the whole file system: block size, number of blocks and inodes, how many are free, a label (like `root`).
- Each group has two **bitmaps**, one bit per block and one bit per inode, saying which are in use. Allocating a block is finding a 0 bit and setting it.
- The **inode table** holds the group's inodes. An inode describes one file: its type, permissions, owner, size, times, how many names point to it, and *where its data is*.
- The rest are **data blocks**.

Notice what an inode *doesn't* contain: a name. Names live in **directories**, which are files whose data is a list of entries "name → inode number". That's why a file can have several names (*hard links*): several entries pointing to the same inode, which counts them.

How does an inode say where its data is? It has 15 block numbers. The first 12 point straight at data blocks. For bigger files, the 13th points to an **indirect** block, a block full of block numbers. The 14th points to a block of indirect blocks (double indirect), and the 15th adds one more level (triple). With 4 KiB blocks, one indirect block holds 1024 numbers, so each level multiplies the reach by 1024. A small file needs no indirection at all; a big one pays for a few extra reads.

### What the driver supports

This ext2 handles both revisions of the format, blocks of 1 to 4 KiB, direct and indirect blocks up to triple, *holes* (ranges of a file never written, which take no blocks), directories, hard links, renames (including moving a directory, which must update its `..` entry), and allocation of inodes and blocks starting from the inode's own group, to keep a file's pieces close together. A file system that uses features it doesn't understand is refused at mount, so it can never damage, say, an ext4 volume by mistake.

## ext2 is a module

Here's the unusual part: ext2 isn't in the kernel. The kernel's own code doesn't know it exists. It lives in a separate file, `/lib/modules/ext2.so`, a **kernel module**, loaded the first time something mounts a file system of type `ext2`, and unloadable again when nothing uses it.

A module is code added to a running kernel. Linux uses them for most drivers. They keep the kernel small, and let you add or update a feature without rebooting. The module's side is short: it registers a file system type when it's loaded, and unregisters it when it's unloaded:

```cpp
# filename: modules/ext2/ext2.cpp
static constinit const os::file_system_type EXT2_FILE_SYSTEM{"ext2", true, &mount};

[[nodiscard]] static auto load(os::module& module, ca::sv::str) noexcept -> ca::result<void> {
	return os::register_file_system_type(EXT2_FILE_SYSTEM, module);
}

[[nodiscard]] static auto unload(os::module&) noexcept -> ca::result<void> {

	os::unregister_file_system_type(EXT2_FILE_SYSTEM);
	return ca::result<void>{};
}

OS_MODULE("ext2", "Linux's second extended file system", &load, &unload);
```

The kernel's side is much bigger, because loading a module means **linking** it into the running kernel.

### What linking means

When you compile a program made of several files, each file becomes an *object file* with holes in it: "call the function `register_file_system_type`, address unknown yet". The **linker** fills those holes once it knows where everything is. A **symbol** is a named thing (a function, a variable), and a **relocation** is a hole: "write the address of symbol X here".

A module is compiled as a **shared object**, which still has some holes, to be filled when it's loaded: the addresses of the kernel functions it calls, and its own internal addresses, which depend on where it lands in memory. So the kernel needs a small **dynamic linker** of its own, running in ring 0:

<figure class="diagram">
<svg viewBox="0 0 760 210" role="img" aria-label="Module loading steps: check, load dependencies, copy segments, apply relocations, protect, run constructors and load">
<defs><marker id="m6g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="10" y="30" width="110" height="70" rx="6" class="primary"/><text x="65" y="58" text-anchor="middle" class="small">1. check</text><text x="65" y="78" text-anchor="middle" class="small muted">format, ABI,</text><text x="65" y="94" text-anchor="middle" class="small muted">build mode</text>
<path d="M120,65 L134,65" class="line" marker-end="url(#m6g)"/>
<rect x="136" y="30" width="110" height="70" rx="6" class="primary"/><text x="191" y="58" text-anchor="middle" class="small">2. needed</text><text x="191" y="78" text-anchor="middle" class="small muted">load its</text><text x="191" y="94" text-anchor="middle" class="small muted">dependencies</text>
<path d="M246,65 L260,65" class="line" marker-end="url(#m6g)"/>
<rect x="262" y="30" width="110" height="70" rx="6" class="primary"/><text x="317" y="58" text-anchor="middle" class="small">3. copy</text><text x="317" y="78" text-anchor="middle" class="small muted">segments into</text><text x="317" y="94" text-anchor="middle" class="small muted">fresh frames</text>
<path d="M372,65 L386,65" class="line" marker-end="url(#m6g)"/>
<rect x="388" y="30" width="110" height="70" rx="6" class="accent"/><text x="443" y="58" text-anchor="middle" class="small">4. relocate</text><text x="443" y="78" text-anchor="middle" class="small muted">fill every hole</text><text x="443" y="94" text-anchor="middle" class="small muted">with an address</text>
<path d="M498,65 L512,65" class="line" marker-end="url(#m6g)"/>
<rect x="514" y="30" width="110" height="70" rx="6" class="primary"/><text x="569" y="58" text-anchor="middle" class="small">5. protect</text><text x="569" y="78" text-anchor="middle" class="small muted">code read-exec,</text><text x="569" y="94" text-anchor="middle" class="small muted">data no-exec</text>
<path d="M624,65 L638,65" class="line" marker-end="url(#m6g)"/>
<rect x="640" y="30" width="110" height="70" rx="6" class="primary"/><text x="695" y="58" text-anchor="middle" class="small">6. start</text><text x="695" y="78" text-anchor="middle" class="small muted">constructors,</text><text x="695" y="94" text-anchor="middle" class="small muted">then load()</text>
<text x="380" y="146" text-anchor="middle" class="small">symbols are looked up in the loader first, then the kernel, then needed modules, then the module itself</text>
<text x="380" y="176" text-anchor="middle" class="small muted">any failure undoes everything and reports why: "module ext2: undefined symbol X"</text>
</svg>
<figcaption>Loading a kernel module is linking it into the running kernel.</figcaption>
</figure>

A few details matter:

- **The check** includes the build mode: debug and release builds of ca lay out some types differently, so a debug module in a release kernel would misread memory. The loader refuses it.
- **The kernel comes first** when looking up symbols. In C++, some variables (inline variables, static members of templates) can be defined in several places and must still be one single object. If the kernel and a module both have one, they must agree on the kernel's. One of the module tests checks exactly that, with a variable the kernel writes and the module reads.
- **Protection** follows the kernel's own rules: after relocation, code is read-and-execute, constants read-only, data writable but not executable.
- **Unloading is refused while the module is in use**: a mounted ext2 file system holds its module.

### A kernel that links twice

For modules to find the kernel's functions, the kernel needs a list of its own symbols *at run time*: a symbol table. But the addresses in that table are only known once the kernel is linked, and the table must be inside the kernel. The solution is to link twice:

<figure class="diagram">
<svg viewBox="0 0 760 170" role="img" aria-label="Two-step kernel link: link once, extract symbols into an assembly file, link again with the table included">
<defs><marker id="m6h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="10" y="40" width="130" height="60" rx="6" class="box"/><text x="75" y="66" text-anchor="middle" class="small">kernel's</text><text x="75" y="84" text-anchor="middle" class="small">object files</text>
<path d="M140,70 L176,70" class="line" marker-end="url(#m6h)"/>
<rect x="180" y="40" width="140" height="60" rx="6" class="primary"/><text x="250" y="66" text-anchor="middle" class="small">link 1</text><text x="250" y="84" text-anchor="middle" class="small mono">kernel-base.elf</text>
<path d="M320,70 L356,70" class="line" marker-end="url(#m6h)"/>
<rect x="360" y="40" width="150" height="60" rx="6" class="primary"/><text x="435" y="66" text-anchor="middle" class="small">list its symbols</text><text x="435" y="84" text-anchor="middle" class="small mono">symbols.S</text>
<path d="M510,70 L546,70" class="line" marker-end="url(#m6h)"/>
<rect x="550" y="40" width="200" height="60" rx="6" class="accent"/><text x="650" y="66" text-anchor="middle" class="small">link 2: the real kernel,</text><text x="650" y="84" text-anchor="middle" class="small">with its symbol table inside</text>
<text x="380" y="140" text-anchor="middle" class="small muted">functions only modules call are marked OS_EXPORT, so the linker doesn't drop them as unused</text>
</svg>
<figcaption>The first link exists only to learn the addresses the second one records.</figcaption>
</figure>

There was one more twist. The kernel is linked with an option that drops every function nothing calls, to keep it small. But a function meant for modules isn't called by the kernel itself, so it would be dropped. Such functions are marked `OS_EXPORT`, which tells the compiler and linker to keep them. After each build, a check goes through every module's unresolved symbols and fails if one isn't in the kernel's table, naming the function that needs exporting. ca's layers are kept whole in the kernel for the same reason, so modules can use ca's containers and formatting like any kernel code.

<div class="keypoints">

In short

- ext2 splits its partition into groups with bitmaps, inodes and data blocks; an inode finds data through direct and indirect block numbers.
- Names live in directories, which map names to inode numbers.
- ext2 is a kernel module: a shared object the kernel links into itself at run time, with its own small dynamic linker.
- The kernel is linked twice so that it can carry a table of its own symbols.

</div>

## The root on a disk

With all the layers in place, here's how the system reaches its real root:

1. The kernel boots on the initrd, which on an installed disk holds almost nothing: just `ext2.so`.
2. Once the drivers have found the disks and their partitions, the kernel looks for an ext2 volume labelled `root`. It reads the label straight from the superblock, without needing the module.
3. It loads the ext2 module from the initrd and mounts the volume.
4. It creates `/dev`, `/proc` and `/tmp` on the new root if needed, **moves** those mounts over, and frees the initrd's tree.

If there's no root volume, the system simply keeps running from the initrd in memory, as it did in its first month.

The disk image the build produces looks like this (part 2 showed where the boot loader sits in it):

| Partition | Size | Contents |
|---|---|---|
| boot | 32 MiB | stage 2, the kernel, a tiny initrd |
| root | 512 MiB | ext2, labelled `root` |
| toolchain | 1.5 GiB | the compiler (GCC, binutils, musl), mounted read-only at `/usr` |
| var | 64 MiB | ext2, labelled `var`; the build never rewrites it |
| free space | | each user's home gets a partition here (part 9) |

Disks are found by label, through links like `/dev/disk/by-label/root`, so nothing depends on the order in which the drivers find them.

## Keeping data safe

A write-back cache has a cost: if the machine stops (power cut, crash) before a dirty block is written, the change is lost. With writes every 5 seconds, up to 5 seconds of work can disappear.

<figure class="diagram">
<svg viewBox="0 0 760 210" role="img" aria-label="Write-back versus synchronous: with write-back a crash loses writes not yet flushed; with synchronous mounts, each system call's writes are on disk when it returns">
<text x="20" y="22" class="title">write-back (default)</text>
<line x1="20" y1="70" x2="740" y2="70" class="grid"/>
<rect x="60" y="44" width="24" height="24" rx="3" class="primary"/>
<rect x="160" y="44" width="24" height="24" rx="3" class="primary"/>
<rect x="260" y="44" width="24" height="24" rx="3" class="primary"/>
<rect x="420" y="44" width="24" height="24" rx="3" class="primary"/>
<line x1="350" y1="36" x2="350" y2="70" class="line accent-line"/>
<text x="356" y="36" class="small">flush (every 5 s)</text>
<line x1="520" y1="36" x2="520" y2="70" class="line dashed"/>
<text x="526" y="56" class="small">crash: the last write is lost</text>
<text x="20" y="104" class="small muted">writes return at once; they reach the disk at the next flush</text>
<text x="20" y="142" class="title">synchronous (homes)</text>
<line x1="20" y1="190" x2="740" y2="190" class="grid"/>
<rect x="60" y="164" width="24" height="24" rx="3" class="accent"/>
<rect x="160" y="164" width="24" height="24" rx="3" class="accent"/>
<rect x="260" y="164" width="24" height="24" rx="3" class="accent"/>
<rect x="420" y="164" width="24" height="24" rx="3" class="accent"/>
<line x1="520" y1="156" x2="520" y2="190" class="line dashed"/>
<text x="526" y="176" class="small">crash: nothing lost</text>
<text x="20" y="206" class="small muted">each call's changes are committed before it returns</text>
</svg>
<figcaption>Write-back trades safety for speed; synchronous mounts trade it back.</figcaption>
</figure>

For users' home directories that's not acceptable, so mounts can be **synchronous**: every block a system call dirties is written before the call returns. One call is one commit, however large, and when `write` returns, the data is on the disk. Homes are mounted that way, and the `passwd` program forces a sync after changing a password. `fsync` (the call a program makes to say "make sure my file is saved") syncs the file's whole file system.

Caches cut both ways, and one bit me from the outside. On November 22nd, a QEMU virtual machine I had left running while the build rewrote the disk image flushed *its* cached blocks over the freshly written root partition, and `/home` was lost with it. The kernel did exactly what it should: flush its dirty blocks. The fix went into the build instead, which now refuses to touch the disk image while any QEMU has it open.

## Testing a file system

ext2 is tested against Linux's own tools, which are the reference for the format. A test script creates disk images with Linux's `mke2fs` in several variants (1 KiB blocks, 4 KiB blocks, the old revision 0, a partitioned disk, and an ext4 image that must be refused), then boots the system on them:

- every file's checksum is compared with the host's;
- stress tests run with ext2 mounted on `/tmp`, including writes larger than the cache;
- back on the host, Linux's checker `e2fsck` must find the written image clean, and `debugfs` reads the copied files back.

The tests are themselves tested: I broke the code on purpose (link counting, `..` handling, indirect blocks, free counts) and checked that a test failed each time.

## What's left

ext2 has no **journal** (a log of changes written before the changes themselves, which lets a file system recover cleanly after a crash), and nothing checks the disk at boot: a crash in the middle of a commit needs `e2fsck` on the host. Directory lookups go through entries one by one. All I/O is done one block at a time, under a single lock for the whole file system, disk waits included: that's the biggest performance limit left in this layer. Drivers can't be modules yet, and there's no NVMe, no USB storage and no hot-plugging.

Next: the network, from Ethernet frames to TCP connections.
