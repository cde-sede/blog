# Booting without borrowing a boot loader

*Part 2 of a series on writing an x86-64 operating system from scratch in C++ on ca, my standard-library-free C++ library.*

Most hobby kernels start with GRUB or Limine, and for good reasons: they hand you a 64-bit CPU, a memory map and a framebuffer, and you never have to think about real mode. I decided early on to write my own anyway. The project exists to show that nothing is borrowed, and the boot loader is the first thing anyone would point at. It also turned out to be small: about 560 lines of assembly for both stages.

This article walks through what those lines do, in the order the CPU runs them.

## The contract first

Before any code, I wrote down what the kernel can expect when it starts. It lives in `boot/protocol.hpp`, and the important thing about it is that it's **macros only**: the assembly of stage 2 includes it with the C preprocessor, and so does the kernel.

```cpp
# filename: boot/protocol.hpp
#define os_boot_magic 0xca05b007ca05b007

#define os_boot_page_tables_address 0x1000
#define os_boot_info_address 0x5000
#define os_boot_memory_map_address 0x6000
#define os_boot_kernel_staging_address 0x1000000
#define os_boot_font_address 0x18000
#define os_boot_video_max_width 1024
#define os_boot_video_max_height 768

#define os_boot_mapped_size 0x40000000
#define os_boot_direct_map_base 0xffff800000000000
#define os_boot_kernel_window_base 0xffffffff80000000

#define os_boot_info_magic 0
#define os_boot_info_memory_map 8
#define os_boot_info_memory_map_count 16
/* ... one offset per field of the boot information ... */
#define os_boot_info_size 96
```

It also fixes the machine state at the kernel's entry point: 64-bit mode, interrupts off, the PICs masked, no IDT, which GDT selectors are loaded, what's mapped where, what's in `rdi`, and which physical memory the loader used. On the C++ side, `os::boot_info` is a plain struct, and a list of `static_assert`s checks each field's offset against these macros. If the assembly and the C++ ever disagree about the layout, the kernel doesn't compile.

A boot loader bug usually shows up as a triple fault with no log, so the cheapest bug is the one the compiler refuses: the layout can't silently drift.

## Stage 1: 440 bytes

The disk is GPT. Its first sector holds a *protective MBR*, a single partition entry that tells old tools "this whole disk is taken". The first 440 bytes of that sector are free for boot code, and that's stage 1.

The BIOS loads it at `0x7c00` and jumps there in 16-bit real mode, with the boot drive number in `dl`. Stage 1 does almost nothing: it sets up segments and a stack, checks that the BIOS supports the INT 13h extensions (LBA addressing instead of cylinders, heads and sectors), reads stage 2 from the first sector of the boot partition into `0x7e00`, and jumps to it. The build passes the stage 2 sector number in as `-Dos_boot_stage2_lba=...`, and writes the MBR's signature and partition table around the code.

The boot partition is a 32 MiB GPT partition of type "BIOS boot". Stage 2 sits at its start, the kernel ELF 64 sectors further, and the initrd right after the kernel.

## Stage 2: from real mode to the kernel

Stage 2 works in five steps:

1. COM1 for the loader's log, the A20 line, the BIOS memory map (E820) into the boot information.
2. The kernel ELF read to 16 MiB through a low bounce buffer and *unreal mode*. Then the initrd, if one starts on the next sector.
3. The VGA BIOS font copied out, and the largest suitable VESA framebuffer mode set.
4. Page tables, the GDT, and long mode, entered straight from real mode.
5. In 64-bit mode: every `PT_LOAD` segment copied to its physical address, then a jump to the ELF entry point.

### A20 and the memory map

The A20 line is a piece of 1980s compatibility: with it off, address bit 20 is forced to zero, so `0x100500` and `0x000500` are the same byte. Stage 2 asks the BIOS to enable it, then tries the "fast A20" port `0x92`, and checks after each attempt by writing to one address and reading the other.

The memory map comes from INT 15h, function `0xe820`, one 24-byte entry at a time, empty ones dropped. The kernel later turns that list into its frame allocator's free ranges.

### Unreal mode

The BIOS can only read disks in real mode, into buffers it can address with 16-bit segments, so below 1 MiB. The kernel, on the other hand, is staged at 16 MiB.

The trick is called **unreal mode**. In protected mode, each segment register has a hidden *descriptor cache* holding its base and limit. When you go back to real mode, loading a segment register updates the base but leaves the limit alone. So if you switch to protected mode for a moment, load `ds` and `es` with a flat 4 GiB descriptor, and switch back, you're in real mode (BIOS calls still work) but 32-bit addresses through `ds` and `es` reach all of memory:

```asm
# filename: boot/stage2.S
enter_unreal16:
	cli
	pushw %ds
	pushw %es
	lgdtl gdt_descriptor
	movl %cr0, %eax
	orb $1, %al
	movl %eax, %cr0
	jmp 1f
1:
	movw $os_boot_data_selector, %bx
	movw %bx, %ds
	movw %bx, %es
	andb $0xfe, %al
	movl %eax, %cr0
	popw %es
	popw %ds
	sti
	ret
```

There's a catch: some BIOSes reload segment registers during a call, which resets the limit, so stage 2 enters unreal mode again after every INT 13h. The loading loop is then simple: read 64 sectors into the bounce buffer at `0x10000`, enter unreal mode, copy them up with 32-bit addresses, repeat.

How many sectors? The loader doesn't know the kernel's size in advance, but the ELF header tells it. In the files the toolchain produces, the section header table comes last, so the file ends at `e_shoff + e_shnum * e_shentsize`:

```asm
# filename: boot/stage2.S
	movl $os_boot_bounce_address, %esi
	cmpl $0x464c457f, (%esi)        /* "\x7fELF" */
	jne 2f
	cmpb $2, 4(%esi)                /* 64-bit */
	jne 2f
	cmpw $0x3e, 0x12(%esi)          /* x86-64 */
	jne 2f
	movzwl 0x3a(%esi), %eax         /* e_shentsize */
	movzwl 0x3c(%esi), %ecx         /* e_shnum */
	imull %ecx, %eax
	addl 0x28(%esi), %eax           /* + e_shoff */
	movl %eax, BOOT_INFO + os_boot_info_kernel_image_size
```

The initrd works the same way. Its first 8 bytes are a magic number, `0x647274696e69736f`, which is `osinitrd` in little-endian ASCII, and the next 8 its size. If the sector after the kernel doesn't start with it, there's no initrd and the boot information says so.

### A framebuffer and a font

Before leaving real mode for good, stage 2 does the two things only the BIOS can do. It copies the VGA BIOS's 8x16 font (256 glyphs, CP437) to `0x18000`, so the kernel has something to draw text with before it loads any font file. Then it walks the VESA mode list and picks the 32-bit direct-color linear framebuffer mode with the most pixels, up to 1024x768. After that call the BIOS text screen is gone, and the loader only logs to the serial port.

Later the kernel drives the display adapter itself (virtio-gpu, or QEMU's standard VGA), and can switch to any mode at run time. The VESA mode is only there to have something to draw on from the first kernel message.

### Skipping protected mode

The usual path to 64-bit mode is real mode, then 32-bit protected mode, then long mode. But protected mode is only a stepping stone here, and the CPU doesn't actually require it. Long mode needs paging with PAE, the `LME` bit in the `EFER` register, and then `PE` and `PG` set in `CR0`. Nothing stops you from setting both bits at once from real mode:

```asm
# filename: boot/stage2.S
	movl %cr4, %eax
	orl $0x20, %eax                 /* CR4.PAE */
	movl %eax, %cr4
	movl $PML4, %eax
	movl %eax, %cr3
	movl $0xc0000080, %ecx          /* EFER */
	rdmsr
	orl $0x100, %eax                /* EFER.LME */
	wrmsr
	lgdtl gdt_descriptor
	movl %cr0, %eax
	orl $0x80000001, %eax           /* CR0.PG | CR0.PE */
	movl %eax, %cr0
	ljmp $os_boot_code_selector, $long_mode_start
```

The far jump loads a 64-bit code segment, and the next instruction runs in long mode. There's no 32-bit code anywhere in the loader.

The page tables are tiny: one page directory of 512 entries, each a 2 MiB page, covering the first 1 GiB of physical memory. That one directory is mapped three times: at address 0 (identity, so the instruction after the jump still exists), at `0xffff800000000000` (the direct map the kernel uses to reach physical memory), and at `0xffffffff80000000` (the window the kernel is linked into). That's three entries in the top-level table, two page directory pointer tables and one page directory: four pages in total, at `0x1000`.

### Copying the kernel into place

Back in a real language, sort of. In 64-bit mode, stage 2 walks the ELF program headers of the staged file. For each `PT_LOAD` segment, it copies `p_filesz` bytes from the file to the segment's physical address and zeroes the rest up to `p_memsz` (that's the `.bss`). It refuses a segment that would overlap the staged file itself. Then it loads the entry point and jumps, with the boot information's address in `rdi`, which is the first argument in the System V calling convention:

```asm
# filename: boot/stage2.S
	movq 0x18(%rbx), %rax           /* e_entry */
	movq $BOOT_INFO, %rdi
	jmp *%rax
```

## The other side of the jump

The kernel is linked at `0xffffffff80100000`. Its entry point (`entry.S`) switches to a proper boot stack with a guard page under it, turns SSE on, and calls `os_main`. Here's how `os_main` starts:

```cpp
# filename: kernel/main.cpp
extern "C" [[noreturn]] auto os_main(const ca::u64 boot_info_address) noexcept -> void {

	const ca::u64 boot_tls = os::arch::install_boot_tls();
	run_constructors();
	ca::result<os::serial_port> com1 = os::serial_port::make(os::serial_port::COM1);
	if (com1)
		os::kernel_console().attach(*com1);
	os::arch::install_descriptor_tables(os::arch::boot_processor_tables());
	os::arch::install_interrupts();
	os::log("kernel: running in ring 0, built on ca\n");

	const os::boot_info& info = *static_cast<const os::boot_info*>(os::direct_map(os::physical_address{boot_info_address}));
	if (info._magic != os_boot_magic) [[unlikely]] {
		os::log("kernel: bad boot information magic {:#x}\n", info._magic);
		os::arch::halt();
	}
	/* ... */
```

Three things here wouldn't exist in a hosted program. TLS is installed before anything else, because ca uses thread-local variables and the kernel is compiled with them like any other program. Global constructors run by hand, because there's no C runtime to call them. And the first output device is the serial port, wrapped as a `ca::result`, because `ca::format_to` works on anything implementing ca's writer interface: the kernel console is a fan-out writer to the serial port and, a little later, the framebuffer.

From here, `os_main` builds the kernel's own page tables, starts the heap, sets up the local APIC and the I/O APICs from ACPI's tables, starts the scheduler, unpacks the initrd, finds the disks and the root file system, and finally starts `/bin/init`. The rest of the series follows roughly that order.

## Was it worth it?

In lines of code, the boot loader is the smallest part of the project, and the least forgiving: a mistake in real mode means a reboot loop or a hang, and the only tools are the serial port and QEMU's `-d int` flag.

Owning it paid off later. When I moved from a raw disk image to a GPT disk with separate boot, root, toolchain and data partitions, the only loader change was where stage 1 looks for stage 2. When the OS got an installer, it could copy the boot code and kernel from whatever disk it booted from, because the format of that disk is mine and documented in one header. And the shared header with `static_assert`s means the boot loader and the kernel have never disagreed about the layout since.

The obvious gap is UEFI: this loader only works on machines (or virtual machines) with a legacy BIOS or a compatibility module.
