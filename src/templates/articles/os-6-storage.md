# Disks, ext2 and a kernel that loads modules

*Part 6 of a series on writing an x86-64 operating system from scratch in C++ on ca, my standard-library-free C++ library.*

For its first month, the system's root lived in memory: the boot loader brought an initrd, the kernel unpacked it into a writable tree, and whatever you changed was gone at power off. This article is about the road from there to a root file system on a real disk: drivers, the interrupt routing they need (which turned out to need an ACPI bytecode interpreter), a block cache, a file system layer, and ext2, which isn't even part of the kernel: it's a module loaded on first mount.

## Three kinds of disk

The kernel has three storage drivers, because QEMU's machine types expose different controllers and I wanted to boot on all of them.

- **Legacy ATA (IDE)**: both channels probed with `IDENTIFY`, LBA28 or LBA48, and bus-master DMA when the controller supports it, falling back to PIO for odd cases (buffers above 4 GiB, unaligned addresses). It's the boot disk on QEMU's `pc` machine.
- **AHCI (SATA)**: a command list per port with 8 commands in flight, MSI interrupts. The boot disk on `q35`.
- **virtio-blk**: the modern virtio-pci transport, one queue with 8 request slots so several threads keep requests in flight, and the caller's buffer described page by page straight from the kernel page tables: no copy. This is what `fbuild -R` boots from.

All three sit behind the same small interface (`read_blocks`, `write_blocks`, `flush_blocks` in 512-byte sectors), and the caller sleeps until the transfer is done. Above them, partition tables (MBR with logical partitions, and GPT with its CRC32 checks and backup header) turn each partition into a block device of its own, with a node in `/dev`.

## Interrupts needed an interpreter

Drivers need interrupts, and on PCI that's harder than it sounds. Modern devices can use MSI or MSI-X (they write a message to the APIC directly) and that's easy. But devices on legacy INTx lines go through the I/O APIC, and which I/O APIC input a given slot's INTA# reaches depends on the motherboard's wiring. The only place that wiring is described is the ACPI **DSDT**, in a method called `_PRT`, written in **AML**: a bytecode language with methods, loops, packages, buffers and register access.

The BIOS also leaves an "interrupt line" number in each device's configuration space, and many hobby kernels trust it. It describes the legacy PIC's view, which stops being right once you use the I/O APIC, so the kernel only falls back to it when there's no `_PRT` to read. To read `_PRT`, I wrote an AML interpreter.

It executes straight from the bytecode: methods with locals and arguments, `If`/`Else`/`While`, packages and `Index` references, buffers and buffer fields, string conversions, and fields over system memory, I/O ports and PCI configuration space. At boot, the DSDT and SSDTs are loaded into a namespace and each device's `_INI` method runs. Then PCI routing evaluates `_PRT` for the root bridges and for bridges that have their own table, and swizzles the pin through bridges that don't. QEMU's `pc` and `q35` tables load completely.

The ACPI code is about 3,500 lines, and loading the namespace costs roughly 20 ms of boot time. It was also immediately useful elsewhere: powering off properly means evaluating `\_PTS` and `\_S5` and writing the sleep type into the PM1 control registers, which is the same interpreter. The kernel shell has an `acpi` command that evaluates any ACPI name and prints the result, which made debugging the interpreter much nicer than reading hex dumps. Its tests compile an ASL source with `iasl` into a table that the boot checks run.

## The block cache

File systems don't talk to drivers directly. They go through a **block cache**, one per device, opened with a block size and a capacity. All of its memory is taken at open time, so the cache can never fail to allocate in the middle of a file system operation.

Its central type is a **pin**:

```cpp
# filename: kernel/fs/block_cache.hpp
[[nodiscard]] auto read_block(os::block_cache& cache, ca::u64 number) noexcept -> ca::result<os::cached_block>;
[[nodiscard]] auto zeroed_block(os::block_cache& cache, ca::u64 number) noexcept -> ca::result<os::cached_block>;
[[nodiscard]] auto sync_block_cache(os::block_cache& cache) noexcept -> ca::result<void>;
```

An `os::cached_block` is move-only and releases its pin when destroyed. While pinned, a block can't be evicted. A few properties took several iterations to get right:

- **Concurrent readers share one read.** If four threads ask for the same block that isn't cached, one disk request goes out and all four wait for it. A failed read leaves nothing behind.
- **Write-back** happens when you ask (`sync`), every 5 seconds from a flusher thread, or when eviction needs a clean block and there isn't one.
- **Writes are never torn.** Each write-back copies the block into a bounce page with interrupts off and writes the copy, so a block being modified while it's written out can't reach the disk half-old, half-new.

The boot checks test this on an in-memory "counting disk": hits, one read shared by four threads, write-back, eviction, waiting while every block is pinned, and failures.

## One tree, many file systems

The file tree is a set of mounted file systems, each with an **operations table** that the generic layer calls:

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

It's a plain table of function pointers, which a file system (or a module) fills in as a constant. Every operation returns a `ca::result`, so "the disk failed in the middle of a rename" travels back to the system call as an error code with no special path.

The generic layer does what's common to all of them: walking paths across mount points (down into a mounted root, `..` back up through the covered directory), symbolic links (40 follows at most, then `ELOOP`), reference counting (a file system may free a node once nobody references it), and the checks: `EXDEV` across file systems, `EBUSY` for mount points, `EROFS` on read-only mounts, and the owner and permission checks on every directory of a path.

The kernel has two file systems built in. **tmpfs** keeps pages per file and a `ca::map` per directory; it serves `/dev`, `/tmp` and the initrd's tree. **proc** shows the kernel's state as text generated on read, with its own names and formats (`/proc/processes`, `/proc/memory`, `/proc/mounts`, a directory per process), not Linux's. Text is generated once when a read starts at offset 0 and kept, so reading in 512-byte pieces sees one consistent moment.

## ext2 is a module

ext2 isn't in the kernel. Nothing in the kernel knows it exists. It's an ELF shared object, `/lib/modules/ext2.so`, loaded the first time something mounts a file system of type `ext2`, and unloaded with `rmmod` when nothing is mounted.

The module's entry point is a macro and two functions:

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

The ext2 driver itself handles revisions 0 and 1, 1 to 4 KiB blocks, direct and indirect blocks up to triple indirection, holes, linear directories, hard links, renames that move `..` with a directory, and inode and block allocation from the bitmaps of the inode's group onward. Anything with features it doesn't understand refuses to mount, so it never writes to an ext4 volume by mistake.

### The loader

Loading a C++ shared object into a kernel meant writing a dynamic linker for ring 0:

1. Check it's an x86-64 `ET_DYN` with a dynamic section, and that its `os_module_info` matches this kernel's module ABI *and* build mode (debug and release differ: `NDEBUG` changes the layout of ca's types).
2. Load the modules it depends on (`DT_NEEDED`) first.
3. Copy its segments into fresh frames in the modules' region, with a guard page after each module.
4. Apply relocations: `RELATIVE` and `RELR`, then `GLOB_DAT`, `JUMP_SLOT` and `64`, and `TPOFF64` for references to the kernel's thread-local variables.
5. Protect each segment: text read-execute, rodata read-only, data read-write, `RELRO` read-only after relocation.
6. Run its constructors, then its `load` function.

Symbols resolve to the loader's own first (`__cxa_atexit`, so a module's static destructors run at unload), then the **kernel's**, then the needed modules', then the module's own. Kernel first matters for C++: an inline variable or a template's static member defined both in the kernel and in a module must be one object, the kernel's. One of the module tests checks exactly that, with a variable the kernel writes and the module reads.

Any failure undoes everything (destructors run, frames and address range given back), logs the reason (`module ext2: undefined symbol X`) and returns an errno. Unloading is refused while the module is held: a mounted ext2 holds its module.

### A kernel that links twice

For modules to bind to the kernel's functions, the kernel needs a symbol table at run time. So it's linked twice. The first link produces `kernel-base.elf`. A script lists its global symbols into an assembly file, `symbols.S`. The second link builds the real kernel with that table included.

The linker's `--gc-sections` complicated this. It drops any function nothing in the kernel calls, including ones only a module would call. So a kernel function meant for modules is marked `OS_EXPORT`, which is just `[[gnu::used, gnu::retain]]`. After each build, a check walks every module's undefined symbols and fails if one isn't in the kernel's table or a needed module, with a message saying which function to export.

ca needed the same treatment. All of ca's layers 1, 2, 4 and 5 stay in the kernel even when the kernel doesn't use them, because a module might, so modules can use ca's containers and formatting like any kernel code.

## The root on a disk

With ext2 as a module, the boot sequence goes like this. The kernel boots on the initrd, which on an installed disk holds nothing but `ext2.so`. Once the disks are found, it looks for an ext2 volume labelled `root` (reading the superblock's label directly, without the module), loads ext2, mounts the volume, creates `/dev`, `/proc` and `/tmp` on it if needed, moves those mounts over, and frees the initrd's tree. No root volume? The system keeps running from the initrd in memory, as it did before.

The disk image the build produces is GPT, 4 GiB sparse:

| Partition | Size | Contents |
|---|---|---|
| boot | 32 MiB | stage 2, the kernel, a tiny initrd |
| root | 512 MiB | ext2 labelled `root` |
| toolchain | 1.5 GiB | GCC, binutils, musl, mounted read-only at `/usr` |
| var | 64 MiB | ext2 labelled `var`, never rewritten by the build |
| free space | | users' home partitions |

Disks are found by label through `/dev/disk/by-label/NAME` links, so nothing depends on probe order.

## Making it durable

A cache that writes back every 5 seconds loses up to 5 seconds of writes on a crash. For users' home directories, that's not acceptable, so mounts accept `MS_SYNCHRONOUS`: every block marked dirty during a system call is committed on the way out of that call. One call, however large, is one commit, and when `write` returns, the data is on the disk. `fsync` syncs the file's whole file system. Homes are mounted synchronous, and `passwd` syncs after changing a password.

Caches cut both ways, though, and one bit me from the outside. On November 22nd, a QEMU guest left running while the build rewrote the disk image flushed its cached blocks over the freshly written root partition, and `/home` was lost with it. The kernel did exactly what it should; the fix went into the build instead: installing now refuses while any QEMU has the disk open, even under `-snapshot`.

## Testing it

ext2 is tested against Linux's own tools. A test script builds images with `mke2fs` in several flavors (1 KiB blocks with indexed directories, 4 KiB, revision 0, a partitioned disk, and an ext4 image that must be refused), then boots the OS on them: checksums of every file compared with the host's, file system stress tests with ext2 mounted on `/tmp`, writes larger than the cache, then `e2fsck -fn` on the written image and `debugfs` to read the copies back on the host. The tests are mutation-tested: break link counting, `..` handling, indirect blocks or free counts on purpose, and a test must fail.

## What's left

ext2 has no journal, and nothing checks a disk at boot: a crash in the middle of a commit needs `e2fsck` on the host. Lookups are linear (no hashed directories). It does its I/O one block at a time, under one mutex for the whole tree, disk I/O included. That's the biggest performance limit left in this layer. Drivers can't be modules yet, because the block device registry is fixed at boot. And there's no NVMe, no USB storage and no hotplug.

Next time: the network stack, which runs in a single kernel thread.
