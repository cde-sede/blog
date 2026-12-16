# From the power button to the kernel

*Part 2 of **Building an operating system, explained**, a series on writing an x86-64 operating system from scratch in C++.*

A kernel is a program, but an unusual one: nobody starts it. On Linux, when you type `./program`, the shell asks the kernel to load the file and run it. When a computer powers on, there's no kernel yet to ask. Something has to find the kernel on the disk, load it into memory, put the processor in the right state, and jump to its first instruction. That something is the **boot loader**.

Most hobby kernels use an existing boot loader such as GRUB or Limine, and for good reasons: they do all of that for you, and hand your kernel a ready-to-use machine. I wrote my own. The project exists to show that nothing is borrowed, and the boot loader is the first thing anyone would point at. It ended up being about 560 lines of assembly.

This part follows what happens, in order, from the moment the power button is pressed until the kernel's first line of C++ runs. Along the way, it covers a fair amount of PC history, because a modern x86-64 processor still starts up pretending to be a chip from 1978.

## The big picture

Here's the whole journey on one page. Each step is explained below.

<figure class="diagram">
<svg viewBox="0 0 760 330" role="img" aria-label="Boot sequence: firmware, stage 1, stage 2, kernel">
<defs><marker id="m2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="10" y="20" width="170" height="80" rx="8" class="box"/>
<text x="95" y="52" text-anchor="middle" class="title">BIOS</text>
<text x="95" y="74" text-anchor="middle" class="small muted">in the motherboard's</text>
<text x="95" y="90" text-anchor="middle" class="small muted">flash memory</text>
<path d="M180,60 L206,60" class="line" marker-end="url(#m2a)"/>
<rect x="210" y="20" width="170" height="80" rx="8" class="primary"/>
<text x="295" y="52" text-anchor="middle" class="title">stage 1</text>
<text x="295" y="74" text-anchor="middle" class="small">440 bytes, first</text>
<text x="295" y="90" text-anchor="middle" class="small">sector of the disk</text>
<path d="M380,60 L406,60" class="line" marker-end="url(#m2a)"/>
<rect x="410" y="20" width="170" height="80" rx="8" class="primary"/>
<text x="495" y="52" text-anchor="middle" class="title">stage 2</text>
<text x="495" y="74" text-anchor="middle" class="small">start of the boot</text>
<text x="495" y="90" text-anchor="middle" class="small">partition</text>
<path d="M580,60 L606,60" class="line" marker-end="url(#m2a)"/>
<rect x="610" y="20" width="140" height="80" rx="8" class="accent"/>
<text x="680" y="52" text-anchor="middle" class="title">kernel</text>
<text x="680" y="74" text-anchor="middle" class="small">C++, 64-bit</text>
<text x="680" y="90" text-anchor="middle" class="small">mode</text>
<text x="95" y="130" text-anchor="middle" class="small">tests the hardware,</text>
<text x="95" y="148" text-anchor="middle" class="small">loads sector 0 at</text>
<text x="95" y="166" text-anchor="middle" class="small mono">0x7c00</text>
<text x="295" y="130" text-anchor="middle" class="small">loads stage 2 from</text>
<text x="295" y="148" text-anchor="middle" class="small">the boot partition</text>
<text x="295" y="166" text-anchor="middle" class="small">and jumps to it</text>
<text x="495" y="130" text-anchor="middle" class="small">memory map, kernel,</text>
<text x="495" y="148" text-anchor="middle" class="small">screen, font, page</text>
<text x="495" y="166" text-anchor="middle" class="small">tables, 64-bit mode</text>
<text x="680" y="130" text-anchor="middle" class="small">receives a</text>
<text x="680" y="148" text-anchor="middle" class="small">description of</text>
<text x="680" y="166" text-anchor="middle" class="small">the machine</text>
<line x1="10" y1="200" x2="750" y2="200" class="grid"/>
<text x="10" y="228" class="small muted">processor mode:</text>
<rect x="10" y="240" width="570" height="34" rx="6" class="box"/>
<text x="295" y="262" text-anchor="middle">16-bit real mode, as in 1978</text>
<rect x="580" y="240" width="170" height="34" rx="6" class="accent"/>
<text x="665" y="262" text-anchor="middle">64-bit long mode</text>
<text x="95" y="306" text-anchor="middle" class="small muted">written by the PC's maker</text>
<text x="395" y="306" text-anchor="middle" class="small muted">written by me, in assembly (about 560 lines)</text>
<text x="680" y="306" text-anchor="middle" class="small muted">written by me, in C++</text>
</svg>
<figcaption>Three programs run before the kernel: the firmware, then the two stages of the boot loader. The switch to 64-bit mode happens at the very end of stage 2.</figcaption>
</figure>

## Step 0: the firmware

When you press the power button, the processor starts executing code stored in a flash chip on the motherboard: the **firmware**. On older PCs, and in the virtual machine this OS uses, that firmware is the **BIOS** (Basic Input/Output System). Newer PCs use **UEFI**, its successor, which works quite differently; this boot loader only supports the BIOS way.

The BIOS checks and initializes the hardware, then looks for something to boot. Its rule is ancient and simple: read the **first sector** of the disk (a sector is 512 bytes), copy it to memory address `0x7c00`, check that its last two bytes are `0x55 0xAA` (the "this is bootable" signature), and jump to it. That's all the BIOS does for you. The 512 bytes it loads are entirely in charge from there.

The BIOS does leave something useful behind, though: a set of **BIOS services**, small routines you call with the `int` instruction (for "interrupt") to read the disk, query the memory, or change the video mode. They only work in the processor's oldest mode, which brings us to the first big idea.

## Step 1: understand the mode you wake up in

### Real mode: 1978 all over again

The first x86 processor, the Intel 8086, was a 16-bit chip: its registers held 16-bit numbers, from 0 to 65,535. With 16 bits you can address 64 KiB of memory, which was too little even then. So Intel added **segments**: an address is made of two 16-bit numbers, a *segment* and an *offset*, and the processor computes the real address as `segment × 16 + offset`.

<figure class="diagram">
<svg viewBox="0 0 760 190" role="img" aria-label="Real mode address: segment times 16 plus offset gives a 20-bit address">
<rect x="40" y="20" width="200" height="44" rx="6" class="primary"/>
<text x="140" y="48" text-anchor="middle" class="mono">segment 0x07c0</text>
<text x="270" y="48" text-anchor="middle" class="title">× 16</text>
<rect x="300" y="20" width="200" height="44" rx="6" class="box"/>
<text x="400" y="48" text-anchor="middle" class="mono">0x07c00</text>
<text x="530" y="48" text-anchor="middle" class="title">+</text>
<rect x="560" y="20" width="160" height="44" rx="6" class="primary"/>
<text x="640" y="48" text-anchor="middle" class="mono">offset 0x0010</text>
<line x1="40" y1="88" x2="720" y2="88" class="line"/>
<rect x="250" y="104" width="260" height="44" rx="6" class="accent"/>
<text x="380" y="132" text-anchor="middle" class="mono">address 0x07c10</text>
<text x="380" y="176" text-anchor="middle" class="small muted">largest possible: 0xffff × 16 + 0xffff, just over 1 MiB</text>
</svg>
<figcaption>Two 16-bit numbers make one 20-bit address. That's how a 16-bit processor reaches 1 MiB of memory.</figcaption>
</figure>

This is **real mode**, and every x86 processor, including the 64-bit one in your laptop, still starts in it, for compatibility. In real mode:

- registers are 16 bits wide (32-bit registers can be used, but addresses are still computed the old way);
- you can reach about 1 MiB of memory, and nothing more;
- there's no protection: any code can touch any memory and any device;
- the BIOS services work.

### Protected mode and long mode

Later processors added better modes. The 80386 (1985) brought **protected mode**: 32-bit addresses (4 GiB), privilege levels (the "rings" from part 1), and *paging*, a way to give each program its own view of memory (part 3 explains it in detail). AMD's x86-64 processors (2003) added **long mode**: 64-bit registers and addresses, and that's where a modern kernel wants to live.

| Mode | Registers | Memory you can reach | BIOS services |
|---|---|---|---|
| Real mode | 16-bit | about 1 MiB | yes |
| Protected mode | 32-bit | 4 GiB | no |
| Long mode | 64-bit | 256 TiB (48-bit addresses) | no |

The catch is in the last column. The BIOS is written for real mode, so the moment you leave it, you can't ask the BIOS to read the disk anymore. A boot loader has to do everything that needs the BIOS *first*, in real mode, and only then switch to 64-bit mode for good. That constraint shapes everything that follows.

<div class="keypoints">

In short

- The BIOS loads the disk's first 512 bytes at `0x7c00` and jumps there.
- The processor starts in 16-bit real mode, where memory addresses stop at about 1 MiB.
- BIOS services (disk, memory, video) only work in real mode, so the boot loader uses them first and switches to 64-bit mode last.

</div>

## Step 2: a contract before any code

Before writing a single instruction, I wrote down what the kernel can expect when it starts: which mode the processor is in, where things are in memory, what's in which register. Two separate programs (the boot loader in assembly and the kernel in C++) have to agree on that, exactly, and a disagreement would show up as a crash with no message at all.

So the contract is one file, `boot/protocol.hpp`, and it's made only of **macros**, which both the assembler and the C++ compiler understand:

```cpp
# filename: boot/protocol.hpp
#define os_boot_magic 0xca05b007ca05b007

#define os_boot_page_tables_address 0x1000
#define os_boot_info_address 0x5000
#define os_boot_memory_map_address 0x6000
#define os_boot_kernel_staging_address 0x1000000
#define os_boot_font_address 0x18000

#define os_boot_info_magic 0
#define os_boot_info_memory_map 8
#define os_boot_info_memory_map_count 16
/* ... one offset per field of the boot information ... */
#define os_boot_info_size 96
```

The boot loader fills a block of memory at `0x5000`, the **boot information**, with what it learned about the machine (the memory map, the screen, the font, where the kernel and its files are). The macros say at which byte offset each field goes. On the C++ side, the kernel reads that block as a normal struct, and a list of `static_assert`s (checks the compiler runs while compiling) compares each field's position in the struct with the macro:

```cpp
# filename: kernel/boot/boot_info.hpp
static_assert(sizeof(os::boot_info) == os_boot_info_size);
static_assert(__builtin_offsetof(os::boot_info, _magic) == os_boot_info_magic);
static_assert(__builtin_offsetof(os::boot_info, _memory_map) == os_boot_info_memory_map);
```

(`offsetof`, the usual way to ask for a field's position, comes from a C header. Without the C library, the kernel asks the compiler directly with `__builtin_offsetof`.)

If the assembly and the C++ ever disagree about where a field is, the kernel doesn't compile. A bug that would have been a silent crash at boot becomes an error message from the compiler.

## Step 3: the disk, and where everything is on it

To understand what stage 1 and stage 2 load, we need a picture of the disk. A disk is a long row of numbered 512-byte **sectors**, and modern disks are divided into **partitions**, independent regions with their own file system. The table describing the partitions uses a format called **GPT** (GUID Partition Table).

GPT keeps the very first sector for compatibility: it holds a *protective MBR*, an old-style partition table claiming that the whole disk is taken, so that old tools don't think it's empty. The first 440 bytes of that sector are free for code, and that's where stage 1 lives.

<figure class="diagram">
<svg viewBox="0 0 760 260" role="img" aria-label="Disk layout: sector 0 holds stage 1, then the GPT, then the boot, root, toolchain and var partitions; the boot partition holds stage 2, the kernel and the initrd">
<defs><marker id="m2b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<text x="10" y="20" class="small muted">the disk, sector 0 on the left</text>
<rect x="10" y="30" width="60" height="56" rx="4" class="accent"/>
<text x="40" y="54" text-anchor="middle" class="small">sector</text>
<text x="40" y="72" text-anchor="middle" class="small">0</text>
<rect x="70" y="30" width="60" height="56" rx="4" class="box"/>
<text x="100" y="63" text-anchor="middle" class="small">GPT</text>
<rect x="130" y="30" width="120" height="56" rx="4" class="primary"/>
<text x="190" y="54" text-anchor="middle">boot</text>
<text x="190" y="74" text-anchor="middle" class="small muted">32 MiB</text>
<rect x="250" y="30" width="150" height="56" rx="4" class="box"/>
<text x="325" y="54" text-anchor="middle">root</text>
<text x="325" y="74" text-anchor="middle" class="small muted">512 MiB, ext2</text>
<rect x="400" y="30" width="190" height="56" rx="4" class="box"/>
<text x="495" y="54" text-anchor="middle">toolchain</text>
<text x="495" y="74" text-anchor="middle" class="small muted">1.5 GiB, the compiler</text>
<rect x="590" y="30" width="70" height="56" rx="4" class="box"/>
<text x="625" y="54" text-anchor="middle">var</text>
<text x="625" y="74" text-anchor="middle" class="small muted">64 MiB</text>
<rect x="660" y="30" width="90" height="56" rx="4" class="empty"/>
<text x="705" y="63" text-anchor="middle" class="small muted">free</text>
<path d="M40,86 L40,130" class="line" marker-end="url(#m2b)"/>
<rect x="10" y="134" width="150" height="66" rx="6" class="accent"/>
<text x="85" y="160" text-anchor="middle" class="small">440 bytes: stage 1</text>
<text x="85" y="180" text-anchor="middle" class="small">then the old table</text>
<text x="85" y="196" text-anchor="middle" class="small mono">55 AA</text>
<path d="M190,86 L300,130" class="line" marker-end="url(#m2b)"/>
<text x="400" y="122" class="small muted">inside the boot partition:</text>
<rect x="250" y="134" width="130" height="66" rx="4" class="primary"/>
<text x="315" y="164" text-anchor="middle">stage 2</text>
<text x="315" y="184" text-anchor="middle" class="small muted">at its start</text>
<rect x="380" y="134" width="40" height="66" rx="4" class="empty"/>
<rect x="420" y="134" width="190" height="66" rx="4" class="accent"/>
<text x="515" y="164" text-anchor="middle">kernel (ELF file)</text>
<text x="515" y="184" text-anchor="middle" class="small muted">64 sectors further</text>
<rect x="610" y="134" width="140" height="66" rx="4" class="box"/>
<text x="680" y="164" text-anchor="middle">initrd</text>
<text x="680" y="184" text-anchor="middle" class="small muted">right after</text>
<text x="380" y="236" text-anchor="middle" class="small muted">stage 1 reads stage 2; stage 2 reads the kernel and the initrd</text>
</svg>
<figcaption>The system's disk. The boot partition holds everything the boot loader needs; the other partitions are file systems the kernel mounts later.</figcaption>
</figure>

The other partitions (root, toolchain, var) are file systems the kernel itself will read much later, in part 6. The boot loader only cares about the first sector and the boot partition, which is a GPT partition of type "BIOS boot": raw space, no file system, where stage 2, the kernel file and the **initrd** sit one after the other. The initrd ("initial RAM disk") is a small archive of files the kernel unpacks into memory at boot, so it has something to work with before it can read a real file system.

## Step 4: stage 1, 440 bytes

440 bytes is enough for about a hundred instructions, so stage 1 does as little as possible:

1. Set up the segment registers and a stack (the BIOS makes few promises about their values).
2. Check that the BIOS supports the **INT 13h extensions**, which let you ask for a sector by its number (LBA, for "logical block address"). The original BIOS disk call used cylinders, heads and sectors, a geometry from the days of floppy disks.
3. Read stage 2 from the first sector of the boot partition into memory at `0x7e00`, right after stage 1 itself.
4. Jump to it.

The BIOS passes the number of the disk it booted from in the `dl` register, which stage 1 keeps, so stage 2 reads from the same disk. The build tells stage 1 where stage 2 is: it passes the sector number in as a compile-time constant, and writes the MBR's partition table and signature around the code.

## Step 5: stage 2, in five steps

Stage 2 has more room and more work. It goes in five steps:

1. **Prepare**: the serial port for log messages, the "A20 line", and the memory map.
2. **Load the kernel and the initrd** to high memory, using a trick called *unreal mode*.
3. **Graphics**: copy the BIOS font and pick a video mode.
4. **Page tables** and the jump to **64-bit mode**.
5. **Place the kernel**: copy its pieces to their final addresses and jump to its first instruction.

### Where things go in memory

It helps to see where stage 2 puts things. Here's the bottom of physical memory during the boot, with the addresses fixed by the contract:

<figure class="diagram">
<svg viewBox="0 0 760 430" role="img" aria-label="Low memory layout during boot">
<text x="20" y="20" class="small muted">address</text>
<text x="200" y="20" class="small muted">what's there during the boot</text>
<g class="mono">
<text x="20" y="48" class="mono small">0x00000</text>
<text x="20" y="80" class="mono small">0x01000</text>
<text x="20" y="112" class="mono small">0x05000</text>
<text x="20" y="144" class="mono small">0x06000</text>
<text x="20" y="176" class="mono small">0x07c00</text>
<text x="20" y="208" class="mono small">0x07e00</text>
<text x="20" y="240" class="mono small">0x10000</text>
<text x="20" y="272" class="mono small">0x18000</text>
<text x="20" y="304" class="mono small">0xa0000</text>
<text x="20" y="336" class="mono small">0x100000</text>
<text x="20" y="368" class="mono small">0x1000000</text>
</g>
<line x1="115" y1="44" x2="190" y2="44" class="grid"/>
<rect x="190" y="30" width="330" height="30" rx="4" class="box"/>
<text x="200" y="50" class="small">the BIOS's data, then VESA scratch space</text>
<rect x="190" y="62" width="330" height="30" rx="4" class="primary"/>
<text x="200" y="82" class="small">page tables for 64-bit mode (4 pages)</text>
<rect x="190" y="94" width="330" height="30" rx="4" class="accent"/>
<text x="200" y="114" class="small">boot information: the kernel reads this</text>
<rect x="190" y="126" width="330" height="30" rx="4" class="accent"/>
<text x="200" y="146" class="small">memory map from the BIOS</text>
<rect x="190" y="158" width="330" height="30" rx="4" class="primary"/>
<text x="200" y="178" class="small">stage 1 (loaded here by the BIOS)</text>
<rect x="190" y="190" width="330" height="30" rx="4" class="primary"/>
<text x="200" y="210" class="small">stage 2</text>
<rect x="190" y="222" width="330" height="30" rx="4" class="box"/>
<text x="200" y="242" class="small">bounce buffer: 64 sectors at a time</text>
<rect x="190" y="254" width="330" height="30" rx="4" class="accent"/>
<text x="200" y="274" class="small">the BIOS font, copied for the kernel</text>
<rect x="190" y="286" width="330" height="30" rx="4" class="box"/>
<text x="200" y="306" class="small">video memory and BIOS code: not RAM</text>
<rect x="190" y="318" width="330" height="30" rx="4" class="accent"/>
<text x="200" y="338" class="small">1 MiB: the kernel's final place</text>
<rect x="190" y="350" width="330" height="30" rx="4" class="primary"/>
<text x="200" y="370" class="small">16 MiB: the kernel file, staged</text>
<text x="540" y="306" class="small muted">real mode reaches up to here</text>
<line x1="530" y1="316" x2="750" y2="316" class="line dashed"/>
<text x="540" y="336" class="small muted">beyond its reach: past 1 MiB</text>
<text x="190" y="412" class="small muted">(not to scale: the gap between 1 MiB and 16 MiB is fifteen times the whole rest)</text>
</svg>
<figcaption>Physical memory during the boot, lowest address at the top. Everything below the dashed line is beyond real mode's reach.</figcaption>
</figure>

Notice the problem at the bottom of that picture: the kernel needs to end up above 1 MiB, which real mode can't reach, and the BIOS disk services only work in real mode. Hold that thought.

### The A20 line

First, a piece of 1980s history that every x86 boot loader still has to deal with. On the 8086, an address that went past 1 MiB simply *wrapped around* to 0, and some programs relied on that. When the 80286 could address more memory, IBM kept those programs working by forcing address line 20 (the 21st bit of every address) to zero, through a gate wired to the keyboard controller. With the gate closed, `0x100500` and `0x000500` are the same byte.

That gate, the **A20 line**, is still closed at power-on on many machines. Stage 2 asks the BIOS to open it, then tries the "fast A20" method (a bit in I/O port `0x92`), and after each attempt checks whether it worked: write a byte at `0x000500`, another at `0x100500`, and see whether they collide.

### Asking the BIOS for a memory map

The kernel will need to know where the RAM is. It's not one simple block from 0 to the top: some ranges belong to the BIOS, some to devices, some to the firmware's tables. Only the BIOS knows, so stage 2 asks it, through the BIOS call `int 0x15` with function `0xe820`. Each call returns one region (start, length, type: usable, reserved, and so on), 24 bytes at a time, until the list ends. Stage 2 drops empty entries and stores the list at `0x6000`, for the kernel's memory allocator (part 3).

### Unreal mode: real mode with a long arm

Now the problem we set aside. The kernel file has to be read from the disk, which needs BIOS calls, which need real mode, where you can only reach the first megabyte. But the kernel is staged at 16 MiB.

The solution is a well-known trick with a funny name: **unreal mode**. It relies on a detail of how the processor handles segments. In protected mode, a segment register doesn't hold a simple number. It selects a **descriptor**, an entry in a table that says where the segment starts (its *base*) and how big it is (its *limit*). Looking that up on every memory access would be slow, so each segment register has a hidden **descriptor cache** that keeps a copy of the base and limit.

The trick: when you return from protected mode to real mode, loading a segment register updates its base (the real-mode way, `segment × 16`), but **leaves the cached limit alone**.

<figure class="diagram">
<svg viewBox="0 0 760 300" role="img" aria-label="Unreal mode: the segment register's hidden limit stays at 4 GiB after returning to real mode">
<defs><marker id="m2c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<text x="20" y="22" class="small muted">the ds register, in three moments</text>
<text x="20" y="60" class="title">1. real mode</text>
<rect x="200" y="38" width="160" height="36" rx="5" class="box"/>
<text x="280" y="61" text-anchor="middle" class="small">visible: 0x0000</text>
<rect x="370" y="38" width="170" height="36" rx="5" class="box"/>
<text x="455" y="61" text-anchor="middle" class="small">hidden base: 0</text>
<rect x="550" y="38" width="190" height="36" rx="5" class="box"/>
<text x="645" y="61" text-anchor="middle" class="small">hidden limit: 64 KiB</text>
<path d="M120,78 L120,112" class="line" marker-end="url(#m2c)"/>
<text x="130" y="100" class="small muted">switch to protected mode, load a flat 4 GiB descriptor</text>
<text x="20" y="150" class="title">2. protected</text>
<rect x="200" y="128" width="160" height="36" rx="5" class="box"/>
<text x="280" y="151" text-anchor="middle" class="small">visible: 0x10</text>
<rect x="370" y="128" width="170" height="36" rx="5" class="box"/>
<text x="455" y="151" text-anchor="middle" class="small">hidden base: 0</text>
<rect x="550" y="128" width="190" height="36" rx="5" class="accent"/>
<text x="645" y="151" text-anchor="middle" class="small">hidden limit: 4 GiB</text>
<path d="M120,168 L120,202" class="line" marker-end="url(#m2c)"/>
<text x="130" y="190" class="small muted">switch back to real mode, reload ds</text>
<text x="20" y="240" class="title">3. "unreal"</text>
<rect x="200" y="218" width="160" height="36" rx="5" class="box"/>
<text x="280" y="241" text-anchor="middle" class="small">visible: 0x0000</text>
<rect x="370" y="218" width="170" height="36" rx="5" class="box"/>
<text x="455" y="241" text-anchor="middle" class="small">hidden base: 0</text>
<rect x="550" y="218" width="190" height="36" rx="5" class="accent"/>
<text x="645" y="241" text-anchor="middle" class="small">hidden limit: 4 GiB</text>
<text x="380" y="284" text-anchor="middle" class="small">real mode again (BIOS calls work), but 32-bit addresses through ds reach all memory</text>
</svg>
<figcaption>Unreal mode: the limit cached in the hidden part of the register survives the return to real mode.</figcaption>
</figure>

So stage 2 switches to protected mode for a few instructions, loads `ds` and `es` with a flat descriptor covering all 4 GiB, and switches straight back. It's in real mode again, so BIOS calls work, but 32-bit addresses through `ds` and `es` now reach all of memory:

```asm
# filename: boot/stage2.S
enter_unreal16:
	cli                          /* no interrupts during the switch */
	pushw %ds
	pushw %es
	lgdtl gdt_descriptor         /* the table of descriptors */
	movl %cr0, %eax
	orb $1, %al                  /* CR0.PE: protected mode on */
	movl %eax, %cr0
	jmp 1f
1:
	movw $os_boot_data_selector, %bx
	movw %bx, %ds                /* loads the 4 GiB limit into the cache */
	movw %bx, %es
	andb $0xfe, %al              /* CR0.PE: protected mode off */
	movl %eax, %cr0
	popw %es                     /* real-mode values again; the limit stays */
	popw %ds
	sti
	ret
```

There's a catch: some BIOSes reload segment registers during their calls, which resets the limit. So stage 2 enters unreal mode again after every disk read. The loading loop is then:

<figure class="diagram">
<svg viewBox="0 0 760 170" role="img" aria-label="Loading loop: BIOS reads 64 sectors into a low buffer, unreal mode copies them to 16 MiB, repeat">
<defs><marker id="m2d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="10" y="40" width="120" height="60" rx="6" class="box"/>
<text x="70" y="66" text-anchor="middle">disk</text>
<text x="70" y="86" text-anchor="middle" class="small muted">boot partition</text>
<path d="M130,70 L236,70" class="line" marker-end="url(#m2d)"/>
<text x="183" y="58" text-anchor="middle" class="small">BIOS read</text>
<text x="183" y="92" text-anchor="middle" class="small muted">64 sectors</text>
<rect x="240" y="40" width="190" height="60" rx="6" class="primary"/>
<text x="335" y="66" text-anchor="middle">bounce buffer</text>
<text x="335" y="86" text-anchor="middle" class="small mono">0x10000 (low)</text>
<path d="M430,70 L556,70" class="line" marker-end="url(#m2d)"/>
<text x="493" y="58" text-anchor="middle" class="small">32-bit copy</text>
<text x="493" y="92" text-anchor="middle" class="small muted">in unreal mode</text>
<rect x="560" y="40" width="190" height="60" rx="6" class="accent"/>
<text x="655" y="66" text-anchor="middle">kernel file</text>
<text x="655" y="86" text-anchor="middle" class="small mono">16 MiB and up</text>
<path d="M655,100 C655,150 70,150 70,118.5 L70,104" class="line dashed" marker-end="url(#m2d)"/>
<text x="380" y="160" text-anchor="middle" class="small muted">repeat until the whole file is copied</text>
</svg>
<figcaption>The BIOS can only write low memory, so every chunk goes through a buffer below 1 MiB.</figcaption>
</figure>

### How big is the kernel?

"Until the whole file is copied" assumes the loader knows the file's size, and the disk has no file system here to say so. But the kernel is an **ELF** file, the standard format for executables on Linux and most Unix systems, and ELF files describe themselves.

An ELF file starts with a header saying what kind of file it is (64-bit, x86-64, executable) and where its other parts are. It contains two tables. The **program headers** list the *segments*: the pieces to load into memory (the code, the read-only data, the writable data), each with its address. The **section headers** list the finer-grained *sections*, which matter to linkers and debuggers. In the files the compiler produces, the section header table comes last, so the file ends right after it:

<figure class="diagram">
<svg viewBox="0 0 760 170" role="img" aria-label="ELF file layout: header, program headers, segments, section headers last; file size equals section header offset plus count times entry size">
<rect x="10" y="30" width="110" height="60" rx="4" class="accent"/>
<text x="65" y="56" text-anchor="middle" class="small">ELF header</text>
<text x="65" y="74" text-anchor="middle" class="small muted">64 bytes</text>
<rect x="120" y="30" width="110" height="60" rx="4" class="primary"/>
<text x="175" y="56" text-anchor="middle" class="small">program</text>
<text x="175" y="74" text-anchor="middle" class="small">headers</text>
<rect x="230" y="30" width="150" height="60" rx="4" class="box"/>
<text x="305" y="64" text-anchor="middle" class="small">code</text>
<rect x="380" y="30" width="110" height="60" rx="4" class="box"/>
<text x="435" y="64" text-anchor="middle" class="small">read-only data</text>
<rect x="490" y="30" width="110" height="60" rx="4" class="box"/>
<text x="545" y="64" text-anchor="middle" class="small">data</text>
<rect x="600" y="30" width="150" height="60" rx="4" class="primary"/>
<text x="675" y="56" text-anchor="middle" class="small">section headers</text>
<text x="675" y="74" text-anchor="middle" class="small muted">last</text>
<line x1="600" y1="104" x2="750" y2="104" class="line"/>
<line x1="10" y1="104" x2="600" y2="104" class="line dashed"/>
<text x="305" y="124" text-anchor="middle" class="small mono">e_shoff</text>
<text x="750" y="124" text-anchor="end" class="small mono">e_shnum × e_shentsize</text>
<text x="380" y="156" text-anchor="middle" class="small">file size = e_shoff + e_shnum × e_shentsize, all three read from the ELF header</text>
</svg>
<figcaption>An ELF file's header says where everything else is, including the end of the file.</figcaption>
</figure>

So after reading the first chunk, stage 2 checks the header (the magic bytes `\x7fELF`, 64-bit, x86-64) and computes the size from three of its fields:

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

The initrd uses an even simpler scheme: its first 8 bytes are a magic number, `0x647274696e69736f` (which spells `osinitrd` when read as text, byte by byte), and the next 8 bytes are its size. If the sector after the kernel doesn't start with that magic, there's no initrd, and the boot information says so.

### A screen and a font

Two more things only the BIOS can do, before leaving real mode for good.

The video card's BIOS contains a font: 256 characters, 8 pixels wide and 16 tall, the one you see in old DOS screens. Stage 2 copies it to `0x18000`, so the kernel can draw text before it has loaded any font file.

Then it picks a video mode through **VESA**, the BIOS's standard interface for graphics modes. It walks the list of modes the card offers, and picks the one with the most pixels (up to 1024x768) that's a **linear framebuffer** with 32 bits per pixel. A linear framebuffer is the simplest possible screen: a block of memory where each pixel is 4 bytes (blue, green, red, unused), row after row. Writing to that memory changes the screen. Part 8 builds the console and the windows on exactly that.

After the mode switch, the BIOS's text screen is gone, and stage 2 can only log to the serial port.

<div class="keypoints">

In short

- Stage 2 opens the A20 gate, asks the BIOS where the RAM is, and loads the kernel and the initrd.
- Unreal mode keeps the BIOS usable while reaching memory above 1 MiB, by exploiting a limit cached inside the processor.
- The kernel's ELF header gives its size; the initrd carries its own.
- Before leaving real mode, stage 2 saves the BIOS font and switches to a graphics mode.

</div>

## Step 6: jumping to 64-bit mode

### What long mode needs

Long mode can't be turned on with a single switch. The processor insists on three things:

1. **Paging must be on.** In long mode, every memory address a program uses is *virtual*: the processor translates it to a physical address through tables in memory, the **page tables**. Part 3 explains paging properly. For now, think of it as a dictionary from "address the program uses" to "real place in RAM", in chunks called pages.
2. The **PAE** bit in control register `CR4` (the page table format long mode uses).
3. The **LME** bit ("long mode enable") in a special register called `EFER`.

Then you turn on protected mode (`PE`) and paging (`PG`) in `CR0`, and you're in.

### Skipping protected mode

The usual path is real mode, then 32-bit protected mode, then long mode, with code for each step. But the processor doesn't require you to *stop* in protected mode: nothing prevents setting `PE` and `PG` in the same instruction, straight from real mode. So that's what stage 2 does:

```asm
# filename: boot/stage2.S
	movl %cr4, %eax
	orl $0x20, %eax                 /* CR4.PAE */
	movl %eax, %cr4
	movl $PML4, %eax                /* the top-level page table */
	movl %eax, %cr3
	movl $0xc0000080, %ecx          /* EFER */
	rdmsr
	orl $0x100, %eax                /* EFER.LME */
	wrmsr
	lgdtl gdt_descriptor
	movl %cr0, %eax
	orl $0x80000001, %eax           /* CR0.PG | CR0.PE, both at once */
	movl %eax, %cr0
	ljmp $os_boot_code_selector, $long_mode_start
```

The final `ljmp` ("long jump") loads a 64-bit code segment, and the instruction it lands on runs in 64-bit mode. There's no 32-bit code anywhere in the loader.

### Three views of the same gigabyte

The page tables stage 2 builds are tiny, because they only need to last until the kernel builds its own. They map the first 1 GiB of physical memory in 2 MiB pages, and they map it **three times**, at three different virtual addresses:

<figure class="diagram">
<svg viewBox="0 0 760 290" role="img" aria-label="Three virtual address ranges map to the same first gigabyte of physical memory">
<defs><marker id="m2e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<text x="20" y="22" class="small muted">virtual addresses</text>
<text x="560" y="22" class="small muted">physical memory</text>
<rect x="20" y="40" width="300" height="56" rx="6" class="box"/>
<text x="34" y="64" class="mono small">0x0000000000000000</text>
<text x="34" y="84" class="small muted">identity: virtual = physical</text>
<rect x="20" y="116" width="300" height="56" rx="6" class="primary"/>
<text x="34" y="140" class="mono small">0xffff800000000000</text>
<text x="34" y="160" class="small muted">the direct map</text>
<rect x="20" y="192" width="300" height="56" rx="6" class="accent"/>
<text x="34" y="216" class="mono small">0xffffffff80000000</text>
<text x="34" y="236" class="small muted">the kernel's window</text>
<rect x="560" y="80" width="180" height="130" rx="6" class="box"/>
<text x="650" y="140" text-anchor="middle">first 1 GiB</text>
<text x="650" y="160" text-anchor="middle" class="small muted">of RAM</text>
<path d="M320,68 L556,120" class="line" marker-end="url(#m2e)"/>
<path d="M320,144 L556,145" class="line" marker-end="url(#m2e)"/>
<path d="M320,220 L556,170" class="line" marker-end="url(#m2e)"/>
<text x="380" y="276" text-anchor="middle" class="small muted">one page directory of 512 entries x 2 MiB, used by all three: four pages of tables in total</text>
</svg>
<figcaption>The same physical gigabyte, reachable from three places.</figcaption>
</figure>

Each mapping has its job:

- **Identity** (virtual = physical): the boot loader's own code is at a low address, and the instruction right after the switch to long mode must still be found at the same place. Without this, turning paging on would pull the floor from under the running code.
- **The direct map** at `0xffff800000000000`: the kernel will reach any physical address by adding this constant. Part 3 makes it cover all of RAM.
- **The kernel's window** at `0xffffffff80000000`: the kernel's code is compiled to run at these addresses, in the top 2 GiB of the address space.

### Putting the kernel in place

Back in 64-bit mode, stage 2 finally has comfortable registers and addresses, and one last job: the kernel file sits at 16 MiB, but it isn't ready to run as is. The program headers say where each segment must live. Stage 2 walks them, and for each loadable segment (`PT_LOAD`) copies its bytes from the file to the physical address the segment asks for (the kernel goes at 1 MiB), then fills the rest of the segment with zeros up to its memory size: that's the `.bss`, the variables that start at zero and take no room in the file. It refuses any segment that would overlap the staged file it's copying from.

Then it jumps to the kernel's entry point, with the address of the boot information in `rdi`. That's not arbitrary: in the standard x86-64 calling convention (System V), `rdi` holds a function's first argument. So the kernel's entry point receives the boot information as a regular C++ parameter.

```asm
# filename: boot/stage2.S
	movq 0x18(%rbx), %rax           /* e_entry: the kernel's first instruction */
	movq $BOOT_INFO, %rdi           /* first argument */
	jmp *%rax
```

## The other side of the jump

The kernel is compiled to run at `0xffffffff80100000`: the kernel window plus 1 MiB, which the window maps to physical 1 MiB, exactly where its code was just copied. A few lines of assembly switch to a proper stack (with an unmapped *guard page* below it, so an overflow crashes cleanly instead of corrupting memory), turn on SSE (the vector registers, which programs will use; the kernel itself never touches them, as part 4 explains), and call `os_main`, the kernel's first C++ function:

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

Read with a normal program in mind, three lines here are surprising:

- **`install_boot_tls()` comes first.** ca uses thread-local variables, and the kernel is compiled like any program that has them. In a normal program, the C runtime prepares that storage before `main`. Here there's no runtime, so it's the very first thing the kernel does.
- **`run_constructors()` is called by hand.** Global C++ objects with constructors normally get built by the runtime before `main`. Again, no runtime, so the kernel walks the list of constructors itself.
- **The first output is the serial port, as a `ca::result`.** Creating it can fail, so it's a result, checked before use. Once attached, every `os::log` goes there, formatted by ca's `format_to`, which works on anything that can be written to. A little later, the screen is attached to the same log.

And the boot information is reached through the direct map: its physical address plus the constant, turned into a pointer. Its magic number is checked first, so a kernel started by anything other than this boot loader stops with a clear message instead of misreading garbage.

From here, `os_main` builds the kernel's own page tables, starts the memory allocator, sets up interrupts and the timer, starts the scheduler, unpacks the initrd, finds the disks and the root file system, and finally starts the first program. The rest of the series follows roughly that order.

## Was it worth writing?

The boot loader is the smallest part of the project in lines, and the least forgiving: a mistake in real mode means a machine that reboots in a loop, or a black screen, with no error message. The only tools are the serial port and QEMU's option to print every interrupt and exception as it happens.

Owning it paid off later, though. When the system moved from a single raw disk image to a GPT disk with separate partitions, the only change in the boot loader was where stage 1 looks for stage 2. When the system got an installer (part 9), it could copy the boot code and kernel from whatever disk it booted from, because the format is mine and fits in one header. And thanks to that header and its compile-time checks, the boot loader and the kernel have never disagreed about where a field is.

What's missing: **UEFI**. This loader needs a BIOS, or a UEFI firmware's compatibility mode, so most recent real machines can't boot it as is.

<div class="keypoints">

In short

- Long mode needs paging, PAE and LME; stage 2 sets them all and jumps from real mode straight to 64-bit mode.
- Its temporary page tables map the first gigabyte three times: identity, direct map, kernel window.
- Stage 2 copies the kernel's segments to their physical addresses and calls it with the boot information as its first argument.
- The kernel then sets up what a C runtime normally would: thread-local storage, global constructors, an output for its log.

</div>

Next: memory. The kernel has one gigabyte mapped and no allocator. Time to build both.
