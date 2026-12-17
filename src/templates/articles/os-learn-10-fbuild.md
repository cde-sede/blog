# What a build system does

*Part 10 of **Building an operating system, explained**, a series on writing an x86-64 operating system from scratch in C++.*

Every part of this series has ended with something being *built*: a boot loader assembled, a kernel compiled and linked, a disk image put together, QEMU started. Something has to run all those steps, in the right order, without redoing work that's already done. That's a **build system**. This part explains what a build system does in general, then looks at the one this OS uses, funcbuild, and why the same language also ended up configuring the compositor, powering the shell and scripting the editor.

## The problem a build system solves

### From source files to a program

A C++ program is many source files. Each `.cpp` file is compiled on its own into an **object file** (`.o`): machine code with holes where it calls functions from other files. The **linker** then combines all object files into one executable and fills in the holes. Libraries are bundles of object files (`.a` archives).

<figure class="diagram">
<svg viewBox="0 0 760 260" role="img" aria-label="Compilation: each source file is compiled into an object file; the linker combines the object files and a library into the kernel">
<defs><marker id="m10a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="20" y="20" width="150" height="40" rx="5" class="box"/><text x="95" y="45" text-anchor="middle" class="small mono">memory.cpp</text>
<rect x="20" y="80" width="150" height="40" rx="5" class="box"/><text x="95" y="105" text-anchor="middle" class="small mono">sched.cpp</text>
<rect x="20" y="140" width="150" height="40" rx="5" class="box"/><text x="95" y="165" text-anchor="middle" class="small mono">ext2.cpp</text>
<path d="M170,40 L256,40" class="line" marker-end="url(#m10a)"/>
<path d="M170,100 L256,100" class="line" marker-end="url(#m10a)"/>
<path d="M170,160 L256,160" class="line" marker-end="url(#m10a)"/>
<text x="213" y="32" text-anchor="middle" class="small muted">compile</text>
<rect x="260" y="20" width="150" height="40" rx="5" class="primary"/><text x="335" y="45" text-anchor="middle" class="small mono">memory.o</text>
<rect x="260" y="80" width="150" height="40" rx="5" class="primary"/><text x="335" y="105" text-anchor="middle" class="small mono">sched.o</text>
<rect x="260" y="140" width="150" height="40" rx="5" class="primary"/><text x="335" y="165" text-anchor="middle" class="small mono">ext2.o</text>
<rect x="260" y="200" width="150" height="40" rx="5" class="primary"/><text x="335" y="225" text-anchor="middle" class="small mono">libca.a</text>
<path d="M410,40 L516,108" class="line" marker-end="url(#m10a)"/>
<path d="M410,100 L516,114" class="line" marker-end="url(#m10a)"/>
<path d="M410,160 L516,122" class="line" marker-end="url(#m10a)"/>
<path d="M410,220 L516,128" class="line" marker-end="url(#m10a)"/>
<rect x="520" y="90" width="100" height="50" rx="6" class="accent"/><text x="570" y="120" text-anchor="middle" class="small">link</text>
<path d="M620,115 L656,115" class="line" marker-end="url(#m10a)"/>
<rect x="660" y="90" width="90" height="50" rx="6" class="box"/><text x="705" y="120" text-anchor="middle" class="small mono">kernel</text>
</svg>
<figcaption>Compiling and linking: one object file per source file, then one link.</figcaption>
</figure>

Compiling files separately has a big advantage: when you change one file, only that file needs compiling again, then the link. On a project with hundreds of files, that's the difference between waiting two seconds and two minutes. But it requires knowing **what depends on what**.

### The dependency graph

A build is a **graph**: each output (a file to produce) depends on inputs (files it's made from), through a command. The build system's two jobs are:

1. **Order**: run a command only after its inputs exist. Commands with no dependency between them can run **in parallel**, on several processor cores.
2. **Staleness**: skip a command whose output is already up to date. The classic rule, from `make` (1976): an output is **stale** if it doesn't exist, or if any input was modified after it.

<figure class="diagram">
<svg viewBox="0 0 760 250" role="img" aria-label="Staleness: after editing sched.cpp, only sched.o and the kernel are stale and get rebuilt; memory.o and ext2.o are skipped">
<defs><marker id="m10b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="20" y="30" width="150" height="40" rx="5" class="box"/><text x="95" y="55" text-anchor="middle" class="small mono">memory.cpp</text>
<rect x="20" y="90" width="150" height="40" rx="5" class="accent"/><text x="95" y="115" text-anchor="middle" class="small mono">sched.cpp (edited)</text>
<rect x="20" y="150" width="150" height="40" rx="5" class="box"/><text x="95" y="175" text-anchor="middle" class="small mono">ext2.cpp</text>
<path d="M170,50 L256,50" class="line" marker-end="url(#m10b)"/>
<path d="M170,110 L256,110" class="line accent-line" marker-end="url(#m10b)"/>
<path d="M170,170 L256,170" class="line" marker-end="url(#m10b)"/>
<rect x="260" y="30" width="150" height="40" rx="5" class="empty"/><text x="335" y="55" text-anchor="middle" class="small mono muted">memory.o: skip</text>
<rect x="260" y="90" width="150" height="40" rx="5" class="accent"/><text x="335" y="115" text-anchor="middle" class="small mono">sched.o: rebuild</text>
<rect x="260" y="150" width="150" height="40" rx="5" class="empty"/><text x="335" y="175" text-anchor="middle" class="small mono muted">ext2.o: skip</text>
<path d="M410,50 L516,104" class="line" marker-end="url(#m10b)"/>
<path d="M410,110 L516,110" class="line accent-line" marker-end="url(#m10b)"/>
<path d="M410,170 L516,116" class="line" marker-end="url(#m10b)"/>
<rect x="520" y="85" width="150" height="50" rx="6" class="accent"/><text x="595" y="115" text-anchor="middle" class="small mono">kernel: relink</text>
<text x="380" y="230" text-anchor="middle" class="small">sched.cpp is newer than sched.o, so sched.o is stale; the new sched.o is newer than the kernel, so the kernel is too</text>
</svg>
<figcaption>Only what depends on the change is redone.</figcaption>
</figure>

### The hidden dependency: headers

There's a catch. A `.cpp` file `#include`s **headers** (`.hpp`), which can include more headers. If you change a header, every source file that includes it, directly or not, must be recompiled, even though the `.cpp` files themselves didn't change. Writing those dependencies by hand is hopeless.

The standard solution: let the compiler tell you. With the `-MMD` flag, the compiler writes, next to each object file, a small **dependency file** (`.d`) listing every header it actually read:

```make
# filename: build/debug/kernel/console/console.d
build/debug/kernel/console/console.o: kernel/console/console.cpp \
  kernel/console/console.hpp \
  ca-lib/src/lib/1-primitives/integers/byte.hpp \
  ca-lib/src/lib/1-primitives/integers/u32.hpp \
  ...
```

Next time, the build system reads that file to know the real inputs of `console.o`. It's always accurate, because it was written by the very compilation it describes.

<div class="keypoints">

In short

- A build is a graph of outputs, inputs and commands; independent commands run in parallel.
- An output is stale if it's missing or older than any of its inputs; up-to-date outputs are skipped.
- The compiler itself records which headers each file used (`-MMD`), so header changes rebuild exactly the right files.

</div>

## funcbuild

funcbuild (`fbuild` on the command line) is the build tool I use. It's older than the OS, and older than the idea of writing one: it started in June 2026, and long before the kernel's first line, it was what I built my projects with, every day. It's a C++ program on ca, about 16,000 lines with its plugins.

Most build tools describe the graph in a special format (a `Makefile`, a `CMakeLists.txt`). funcbuild instead is a small, **functional programming language**, in which a build is an ordinary program that computes a list of commands and runs them.

### The language in six ideas

**1. Definitions are lazy.** `NAME = expr` defines something that's computed the first time it's used, then remembered. So the order of definitions in a file doesn't matter, and nothing is computed unless something needs it. `NAME ~= expr` is the eager form, for when order does matter.

```fbuild
GREETING = "hello {NAME}"     # uses NAME, defined below: fine
NAME = "world"
UNUSED = read([huge.txt])     # never read, since nothing uses UNUSED
```

**2. Commands are lists of words, not shell lines.** A backtick string is an **argument vector**: each word is a separate argument, and `{...xs}` splices a whole list in.

```fbuild
`{CXX} {...CXXFLAGS} -c {s} -o {o}`
```

Why does that matter? In a shell line, a file name containing a space, a quote or a `$` must be escaped, or it breaks the command (or worse). Here, there's no shell in between: `{s}` is exactly one argument, whatever characters it contains.

**3. Paths have their own literal.** `[kernel/**/*.cpp]` is every `.cpp` file under `kernel/`, at any depth.

**4. Pipes map.** `xs |> f` applies `f` to `xs`, and when `xs` is a list, to each element. `[user/*.cpp] |> s -> with_suffix(s, ".o")` turns a list of sources into a list of object paths.

**5. Conditions are guards.** `a when cond else b` is the if/else, and `where` gives local names:

```fbuild
MODE = "release" when opts.release else "debug"
cxx = (root, prefix, s) -> unit(s, o, `{CXX} {...CXXFLAGS} -c {s} -o {o}`) where o = object(root, prefix, s)
```

**6. Everything is type-checked before anything runs.** The checker is **gradual**: what it can't know about fits anything, but a wrong argument, an unknown field, or a call to something that isn't a function stops the script with `FILE:LINE:COL: error`, before a single file is built. A build that fails after twenty minutes because of a typo in its last step is something this rules out.

Running commands is one builtin, `run`. A list of commands runs in parallel, `a >> b` runs `b` after `a` has finished, and a `(label, commands)` pair names a group in the live display.

## The OS's build, piece by piece

The OS's whole build is one funcbuild script of about 400 lines of code (670 with comments and blank lines). Let's read the important parts.

### Options

Command-line options are declared as a schema, and `--help` comes for free:

```fbuild
# filename: .fb
opts = Parser<{
	release:  {short: "-r", long: "--release", help: "optimized build (-O2, NDEBUG)", type: "bool"},
	run:      {short: "-R", long: "--run", help: "install into build/disk.img, then boot it in QEMU", type: "bool"},
	tests:    {short: "-t", long: "--tests", help: "run the kernel's boot checks (-DRUNTESTS)", type: "bool"},
	init:     {short: "-I", long: "--init", help: "program of user/ that /bin/init links to (default fsh; empty: no init, the kernel shell at once)", type: "str", default: "fsh"},
}>

MODE = "release" when opts.release else "debug"
OUT  = "build/{MODE}"
```

### Flags

Compiler flags are lists built from other lists. The kernel's flags are ca's, plus what code running in ring 0 needs. Each of these was explained in an earlier part:

```fbuild
# filename: .fb
CXXFLAGS = concat(CA_FLAGS, List<
	"-mcmodel=kernel", "-mno-red-zone", "-fno-pic", "-fno-pie", "-fno-stack-protector",
	"-mgeneral-regs-only",
	"-ffunction-sections", "-fdata-sections", "-I."
>, TEST_FLAGS)
```

`-mcmodel=kernel` because the kernel is linked in the top 2 GiB of the address space (part 3); `-mno-red-zone` because ordinary code may keep data just below the stack pointer (the *red zone*), and in the kernel an interrupt can arrive at any moment and push onto that same stack; `-mgeneral-regs-only` because the kernel never touches the vector registers, so it doesn't have to save them on every system call (part 4).

### Staleness, with header dependencies

A compilation unit is a small map: its source, its object, its command. Its real inputs come from the `.d` file the compiler wrote last time; if there's none yet (first build), the source alone:

```fbuild
# filename: .fb
made_deps = d -> filter(split(replace(replace(read(d), "\\\n", " "), "\n", " "), " "), x -> x != "" and not ends_with(x, ":"))
deps      = u -> made_deps(d) where d = with_suffix(u.obj, ".d") when exists(d) else List<u.src>

task = u -> labelled(u) when FORCE or stale(u.obj, ...(deps(u) |> x -> path(x)))
```

`made_deps` reads the `.d` file, joins its continued lines, splits it into words and drops the `target:` word. `task` gives the unit's command if its object is stale, and `nil` otherwise; `run` skips `nil`.

### A dependency that isn't a file

Some build options change how *every* kernel file compiles without touching any file. Turning `-t` on adds `-DRUNTESTS` to every kernel compilation, which includes the boot tests. Timestamps can't see that: no input file changed, so nothing looks stale, and you'd get a kernel half with tests, half without.

The trick is to *turn the option into a file*:

<figure class="diagram">
<svg viewBox="0 0 760 230" role="img" aria-label="Stamp file: the script writes tests.stamp only when the option changes; every kernel unit depends on it, so toggling -t rebuilds them all, and leaving it alone rebuilds nothing">
<defs><marker id="m10c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="20" y="70" width="150" height="60" rx="6" class="primary"/><text x="95" y="96" text-anchor="middle" class="small">fbuild -t</text><text x="95" y="114" text-anchor="middle" class="small muted">or without -t</text>
<path d="M170,100 L246,100" class="line" marker-end="url(#m10c)"/>
<text x="208" y="90" text-anchor="middle" class="small muted">only if</text>
<text x="208" y="122" text-anchor="middle" class="small muted">different</text>
<rect x="250" y="60" width="190" height="80" rx="6" class="accent"/>
<text x="345" y="88" text-anchor="middle" class="small mono">tests.stamp</text>
<text x="345" y="110" text-anchor="middle" class="small">"RUNTESTS"</text>
<text x="345" y="128" text-anchor="middle" class="small">or "no tests"</text>
<path d="M440,80 L536,40" class="line" marker-end="url(#m10c)"/>
<path d="M440,100 L536,100" class="line" marker-end="url(#m10c)"/>
<path d="M440,120 L536,160" class="line" marker-end="url(#m10c)"/>
<rect x="540" y="20" width="200" height="38" rx="5" class="box"/><text x="640" y="44" text-anchor="middle" class="small mono">kernel/main.o</text>
<rect x="540" y="80" width="200" height="38" rx="5" class="box"/><text x="640" y="104" text-anchor="middle" class="small mono">kernel/console/console.o</text>
<rect x="540" y="140" width="200" height="38" rx="5" class="box"/><text x="640" y="164" text-anchor="middle" class="small mono">... every kernel unit</text>
<text x="380" y="214" text-anchor="middle" class="small">a new stamp is newer than every kernel object, so they all rebuild; an unchanged stamp changes nothing</text>
</svg>
<figcaption>A stamp file turns a build option into something timestamps can see.</figcaption>
</figure>

```fbuild
# filename: .fb
TESTS_STAMP = path("{OUT}/tests.stamp")
TESTS_TEXT  = "RUNTESTS\n" when opts.tests else "no tests\n"
write(TESTS_STAMP, TESTS_TEXT) when not exists(TESTS_STAMP) or read(TESTS_STAMP) != TESTS_TEXT
kernel_task = u -> labelled(u) when FORCE or stale(u.obj, TESTS_STAMP, ...(deps(u) |> x -> path(x)))
```

The script rewrites the stamp only when its text would change, and adds it to every kernel unit's inputs.

### The whole pipeline

And then the entire build is one expression: stages run one after the other (`>>`), and inside each stage, everything runs in parallel:

```fbuild
# filename: .fb
run(
	("compile", concat(CA_TASKS, KERNEL_TASKS, MODULE_TASKS, BOOT_TASKS, USER_CA_TASKS, RUNTIME_TASKS, PROGRAM_TASKS, FOLDER_TASKS, LIBRARY_TASKS, FBUILD_TASKS, TS_TASKS))
	>> ("archive", concat(List<archive, user_archive, runtime_archive>, library_archives))
	>> ("sdk", List<sdk>)
	>> ("programs", PROGRAM_LINKS)
	>> ("strip", PROGRAM_STRIPS)
	>> ("parsers", PARSER_LINKS)
	>> ("link", List<kernel, boot>)
	>> ("modules", MODULE_LINKS_FIRST)
	>> ("modules", MODULE_LINKS_LATER)
	>> ("check modules", MODULE_CHECKS)
	>> ("strip modules", MODULE_STRIPS)
	>> ("initrd", List<initrd, boot_initrd>)
	>> ("boot partitions", List<live_part, disk_part>)
	>> ("image", image)
	>> ("root", root_image)
)

run(("qemu", qemu)) when opts.run
```

<figure class="diagram">
<svg viewBox="0 0 760 262" role="img" aria-label="The OS build pipeline: compile everything in parallel, archive, programs, link kernel and boot loader, modules, initrd, boot partitions, disk image, root, then QEMU">
<defs><marker id="m10d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="10" y="20" width="170" height="110" rx="6" class="accent"/>
<text x="95" y="44" text-anchor="middle" class="small title">compile</text>
<text x="95" y="66" text-anchor="middle" class="small">ca (twice), kernel,</text>
<text x="95" y="84" text-anchor="middle" class="small">modules, boot loader,</text>
<text x="95" y="102" text-anchor="middle" class="small">programs, libraries,</text>
<text x="95" y="120" text-anchor="middle" class="small">tree-sitter parsers</text>
<path d="M180,75 L206,75" class="line" marker-end="url(#m10d)"/>
<rect x="210" y="20" width="160" height="110" rx="6" class="primary"/>
<text x="290" y="44" text-anchor="middle" class="small title">libraries</text>
<text x="290" y="66" text-anchor="middle" class="small">archives (.a),</text>
<text x="290" y="84" text-anchor="middle" class="small">the SDK, programs</text>
<text x="290" y="102" text-anchor="middle" class="small">linked and stripped</text>
<path d="M370,75 L396,75" class="line" marker-end="url(#m10d)"/>
<rect x="400" y="20" width="160" height="110" rx="6" class="primary"/>
<text x="480" y="44" text-anchor="middle" class="small title">kernel</text>
<text x="480" y="66" text-anchor="middle" class="small">kernel + boot linked,</text>
<text x="480" y="84" text-anchor="middle" class="small">modules linked against</text>
<text x="480" y="102" text-anchor="middle" class="small">its symbols, checked</text>
<path d="M560,75 L586,75" class="line" marker-end="url(#m10d)"/>
<rect x="590" y="20" width="160" height="110" rx="6" class="primary"/>
<text x="670" y="44" text-anchor="middle" class="small title">images</text>
<text x="670" y="66" text-anchor="middle" class="small">initrd, boot partition,</text>
<text x="670" y="84" text-anchor="middle" class="small">live image, root's</text>
<text x="670" y="102" text-anchor="middle" class="small">ext2 image</text>
<path d="M670,130 L670,176" class="line dashed" marker-end="url(#m10d)"/>
<rect x="560" y="180" width="190" height="60" rx="6" class="box"/>
<text x="655" y="206" text-anchor="middle" class="small">-R: install into disk.img,</text>
<text x="655" y="224" text-anchor="middle" class="small">boot it in QEMU</text>
<text x="20" y="190" class="small">each box is one or more stages; inside a stage, everything</text>
<text x="20" y="210" class="small">runs in parallel; a stage starts when the previous one is done</text>
<text x="20" y="250" class="small muted">a stage whose outputs are all up to date costs only the staleness checks</text>
</svg>
<figcaption>The OS's build, from source files to a running QEMU, grouped into four steps.</figcaption>
</figure>

That's the order the earlier parts described: ca compiled twice (once for the kernel, once for programs), the kernel linked twice around its symbol table (for the modules of part 6), modules linked and checked against it, the initrd, the boot partition, the disk image, and QEMU.

### Generating files, not just running commands

A build script can also *write* files. The initrd (part 6), the archive of files the kernel boots on, is produced as assembly source by the script: one entry per file with its kind, permissions and path, and the file's bytes pulled in with the assembler's `.incbin` directive:

```fbuild
# filename: .fb
initrd_entry = (i, e) -> cat("\t.balign 8\n\t.long {e.kind}, 0{e.mode}, path_{i}_end - path_{i}, 0\n\t.quad data_{i}_end - data_{i}\n",
	"path_{i}:\n\t.ascii \"{e.path}\"\npath_{i}_end:\n\t.byte 0\n\t.balign 8\ndata_{i}:\n", incbin(e), "data_{i}_end:\n")
```

The script writes that text to `initrd.S` only when it changed (so its timestamp only moves when needed), and the assembler turns it into the archive the boot loader stages. Likewise, `compile_commands.json`, the file that tells an editor's C++ language server how each file is compiled, is one `json_write` over the list of compilation units.

<div class="keypoints">

In short

- funcbuild is a small functional language: lazy definitions, commands as argument lists, path literals, mapping pipes, guards, and a type check before anything runs.
- The OS's build reads header dependencies from the compiler's `.d` files and turns build options into stamp files.
- The whole build is a pipeline of parallel stages, from compiling to booting QEMU.

</div>

## A language you can embed

The funcbuild interpreter is a library, and four programs of the OS link it in: the proxy, the compositor, the shell and the editor. **Embedding** a language means a program carries the interpreter inside it, runs scripts with it, and exchanges values with them.

### As a configuration language

The proxy (part 7) and the compositor (part 8) use it to read their configuration, always the same way:

<figure class="diagram">
<svg viewBox="0 0 760 200" role="img" aria-label="Configuration pattern: run the user's file, type-check it, read the globals, copy them into C++ structures, free the interpreter">
<defs><marker id="m10e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="10" y="40" width="160" height="70" rx="6" class="box"/><text x="90" y="70" text-anchor="middle" class="small">1. run the user's</text><text x="90" y="90" text-anchor="middle" class="small">file (type-checked)</text>
<path d="M170,75 L196,75" class="line" marker-end="url(#m10e)"/>
<rect x="200" y="40" width="170" height="70" rx="6" class="primary"/><text x="285" y="70" text-anchor="middle" class="small">2. read the globals:</text><text x="285" y="90" text-anchor="middle" class="small">settings, bindings...</text>
<path d="M370,75 L396,75" class="line" marker-end="url(#m10e)"/>
<rect x="400" y="40" width="170" height="70" rx="6" class="primary"/><text x="485" y="70" text-anchor="middle" class="small">3. check and copy into</text><text x="485" y="90" text-anchor="middle" class="small">C++ structures</text>
<path d="M570,75 L596,75" class="line" marker-end="url(#m10e)"/>
<rect x="600" y="40" width="150" height="70" rx="6" class="accent"/><text x="675" y="70" text-anchor="middle" class="small">4. free the</text><text x="675" y="90" text-anchor="middle" class="small">interpreter</text>
<text x="380" y="160" text-anchor="middle" class="small">a mistake reports funcbuild's error with its line and column, and the setting's name;</text>
<text x="380" y="180" text-anchor="middle" class="small">and a compositor reload that fails keeps the old configuration</text>
</svg>
<figcaption>Using a script as a configuration file: run, read, copy, forget.</figcaption>
</figure>

What makes it a good configuration language is the type checker. The compositor ships a file declaring its types (`Desktop`, `Bind`, `Rule`...), and the default configuration requires it:

```fbuild
# filename: /share/comp/default.fb
require([/share/comp/comp.fb])

desktops = List<
	Desktop("tiling", "master_stack"), Desktop("tiling", "master_stack"), Desktop("tiling", "dwindle"),
	Desktop("tiling", "master_stack"), Desktop("tiling", "monocle"), Desktop("floating", "")
>
bindings = List<
	Bind("mod+r", "exec", "runner"),
	Bind("mod+Tab", "overview", "")
>
```

A binding with a missing argument or a misspelled field is a type error with a line and column, reported before the compositor changes anything. `comp --check FILE` runs that check alone, on the host as well as in the OS.

### As half of a shell

fsh (part 9) asked much more of the interpreter: parsing a *fragment* of a line that stops at the shell's own operators (`sh.|`, `sh.||`), handing backtick bodies to the shell's command parser, keeping one type-checking session across every line typed (so a name defined on one line is known on the next), and lazy **streams**, so that `.lines()` on a process can be read while the process is still writing. Each of these went into funcbuild's embedding interface as fsh needed it.

### As an editor's scripting language

offcut (part 9) adds **host objects**: buffers, windows and keys are C++ objects that scripts call methods on. But a type checker can't see inside C++. So offcut ships a file of typed **stubs**, funcbuild declarations of each object's methods with no body, and scripts read it through a `#require` comment. The language server then knows what those objects offer, and scripts get completion and type errors even though the real methods live in C++.

## The language server

Part 9 introduced the Language Server Protocol. `fbuildd` is funcbuild's language server: diagnostics from the type checker as you type, hover showing each name's type, completion, go-to-definition (into required files too), and the stub files above. offcut uses it for `.fb` files, inside the OS as well as outside, so editing the compositor's configuration in the OS shows type errors before you even save.

## Plugins

The builtins that aren't part of the core (regular expressions, file system helpers, string functions, math, option parsing) are **plugins**: shared libraries loaded when funcbuild starts. In the OS they live in `/lib/fbuild` and load through ca's dynamic loader, `ca::dl`. Each plugin also gives the type checker the signatures of its builtins, so calls into a plugin are checked like any other.

## Running funcbuild inside the OS

`/bin/fbuild` runs in the OS, with its plugins, and a small demo build exercises it: parallel steps, staleness, reading and writing files, and running commands, all with the programs of `/bin`:

```fbuild
# filename: /share/fbuild/demo.fb
SRC = path("in.txt")
OUT = path("out.txt")
write(SRC, "hello from fbuild\n") when not exists(SRC)

steps = List<"one", "two", "three", "four"> |> n -> `echo step {n}`
run(("echo", steps))
run(("ls", `ls -l {SRC}`))
write(OUT, read(SRC)) when stale(OUT, SRC)
print(read(OUT))
print(shell(`uname -a`))
```

Porting it pushed the kernel in useful ways. Loading plugins needed **file-backed `mmap`**: mapping a file's contents into memory, so the loader can place the plugin's code where it belongs. It also needed `/proc/self/auxv` (part 9's auxiliary vector, as a file), `process_vm_readv` and `sched_getaffinity` (which processors a process may run on). And funcbuild's live display, a tree of running commands with spinners and the last lines of each command's output, is drawn with escape sequences, which the kernel console interprets (part 8).

## Why it's everywhere

Creating a language for a tool is almost always a bad idea. It adds a syntax for people to learn and an implementation to maintain, for very little over a configuration format or a scripting language that already exists.

funcbuild wasn't created for the OS, though. It was a love project with mature ideas, one I already used every day, and adding it to another love project cost me nothing. The point was never to have a single syntax to remember. It was to use a tool I liked developing inside a project I liked building. And it already followed the rules the kernel follows: built on ca, no standard library, every error a `ca::result`, so it went in without being bent to fit.

It also made funcbuild better. Each program that embedded it asked for something the build tool had never needed: fragments and host operators for the shell, streams for process output, host objects and stub files for the editor. The language grew those features because a real program needed them, the same way the kernel pushed ca.

Next, the last part: what the kernel taught the library, and how the whole thing is tested.
