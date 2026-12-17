# One language for the build, the shell and the configuration

*Part 10 of a series on writing an x86-64 operating system from scratch in C++ on ca, my standard-library-free C++ library.*

funcbuild has come up in almost every article: it builds the OS, it configures the proxy and the compositor, it's half of the shell, and it's the editor's scripting language. This part is about the language itself, why the OS uses it everywhere, and what running it *inside* the OS took.

## A build language, first

funcbuild (`fbuild` on the command line) is older than the OS, and older than the idea of writing one. It started in June 2026 as a build tool, and long before the kernel's first line it was what I built my projects with, every day. Today it's a C++ program on ca, about 16,000 lines with its plugins.

The language is small and functional. A few things set its tone:

- **Definitions are lazy.** `NAME = expr` defines something that's computed the first time it's used, then remembered. The order of definitions in a file doesn't matter, and nothing is computed that isn't needed. `NAME ~= expr` is the eager form, for when it does matter.
- **Commands are values.** A backtick string is an argument vector, not a shell line: `` `{CXX} {...CXXFLAGS} -c {s} -o {o}` `` builds a list of words, with `{...xs}` splicing a list in. No quoting problems, no shell in between.
- **Paths have their own literal**: `[kernel/**/*.cpp]`.
- **Pipes map.** `xs |> f` applies `f` to `xs`, and when `xs` is a list, to each element.
- **Conditions are guards.** `a when cond else b` is the if/else, and `where` gives local names.
- **Everything is type-checked before anything runs.** The checker is gradual: what it can't know fits anything, but a wrong argument, an unknown field or a call to something that isn't a function stops the script with `FILE:LINE:COL: error`, before it's built a single file.

Running commands is one builtin, `run`. A list of commands runs in parallel, `a >> b` runs `b` after `a`, and a `(label, commands)` pair names a group in the live display.

## The OS's build, in funcbuild

The OS's whole build is one script of about 400 lines of code (670 with comments and blank lines). Here's how it reads, piece by piece.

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

Flags are lists built from other lists. The kernel's are ca's flags plus what ring 0 needs (no red zone, the kernel code model, no vector registers):

```fbuild
# filename: .fb
CA_FLAGS = concat(List<
	"-std=c++2c", "-nostdinc++", "-fno-exceptions", "-fno-rtti",
	"-Wall", "-Wextra", "-Wpedantic", "-Werror",
	"-fno-omit-frame-pointer", "-mno-omit-leaf-frame-pointer",
	"-MMD", "-MP", "-Ica-lib/src/lib"
>, MODE_FLAGS)

CXXFLAGS = concat(CA_FLAGS, List<
	"-mcmodel=kernel", "-mno-red-zone", "-fno-pic", "-fno-pie", "-fno-stack-protector",
	"-mgeneral-regs-only",
	"-ffunction-sections", "-fdata-sections", "-I."
>, TEST_FLAGS)
```

A compilation unit is a small map, and whether it needs rebuilding comes from the dependency file the compiler wrote last time (`-MMD`), so touching a header rebuilds only the files that include it:

```fbuild
# filename: .fb
cxx = (root, prefix, s) -> unit(s, o, `{CXX} {...CXXFLAGS} -c {s} -o {o}`) where o = object(root, prefix, s)

made_deps = d -> filter(split(replace(replace(read(d), "\\\n", " "), "\n", " "), " "), x -> x != "" and not ends_with(x, ":"))
deps      = u -> made_deps(d) where d = with_suffix(u.obj, ".d") when exists(d) else List<u.src>

task = u -> labelled(u) when FORCE or stale(u.obj, ...(deps(u) |> x -> path(x)))
```

A unit that's up to date gives `nil`, and `run` skips it.

Some build options don't touch any file, which plain timestamps can't see. Turning `-t` on or off changes a compiler flag for every kernel unit, so the script keeps a small stamp file whose contents say whether tests were on, rewrites it only when that changes, and makes every kernel unit depend on it:

```fbuild
# filename: .fb
TESTS_STAMP = path("{OUT}/tests.stamp")
TESTS_TEXT  = "RUNTESTS\n" when opts.tests else "no tests\n"
write(TESTS_STAMP, TESTS_TEXT) when not exists(TESTS_STAMP) or read(TESTS_STAMP) != TESTS_TEXT
kernel_task = u -> labelled(u) when FORCE or stale(u.obj, TESTS_STAMP, ...(deps(u) |> x -> path(x)))
```

And then the whole build is one pipeline, each stage a parallel group, the stages in order:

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

That's the order the earlier articles described: ca compiled twice, the kernel linked twice around its symbol table, modules linked and checked against it, the initrd, the boot partition, the disk image, then QEMU.

The script does more than run commands. The initrd is generated as assembly *text* by the script itself: one entry per file with its kind, mode and path, then the file's bytes pulled in with `.incbin`:

```fbuild
# filename: .fb
initrd_entry = (i, e) -> cat("\t.balign 8\n\t.long {e.kind}, 0{e.mode}, path_{i}_end - path_{i}, 0\n\t.quad data_{i}_end - data_{i}\n",
	"path_{i}:\n\t.ascii \"{e.path}\"\npath_{i}_end:\n\t.byte 0\n\t.balign 8\ndata_{i}:\n", incbin(e), "data_{i}_end:\n")
```

The script writes that text to `initrd.S` only when it changed, and the assembler turns it into the archive the boot loader stages. `compile_commands.json` for the editor is one `json_write` over the compilation units.

## Beyond builds: an embeddable language

The interpreter is a library, and four programs of the OS link it in: the proxy, the compositor, the shell and the editor. Each uses it differently.

**As a configuration language** (the proxy and the compositor), the pattern is the same. Run the user's file, read the globals you care about, copy them into your own C++ structures, and free the interpreter. The compositor reads `settings`, `desktops`, `bindings`, `rules` and `autostart`, checking each field's type and range as it goes, so a mistake reports both funcbuild's error and the setting's name.

What makes it a good configuration language is the type checker. The compositor ships a file declaring its types:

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

`Desktop` and `Bind` are funcbuild types defined in `comp.fb`, so a binding with a missing argument or a misspelled field is a type error with a line and column, reported before the compositor changes anything. `comp --check FILE` runs that check alone, on the host as well as in the OS.

**As half of a shell** (fsh, part 9), the interpreter needed more: parsing a *fragment* of a line that stops at the shell's operators (`sh.|`, `sh.||`), handing backtick bodies to the shell's own command parser, keeping one type-checking session across every line typed, and lazy *streams* so that `.lines()` on a process can be read as it writes. Those went into funcbuild's embedding API one by one as fsh needed them.

**As an editor's scripting language** (offcut), it adds host objects: buffers, windows and keys are C++ objects the scripts call methods on. A file of typed stubs, read through a `#require` comment, tells the language server what those objects offer, so scripts get completion and type errors even though the real methods live in C++.

## The language server

`fbuildd` is funcbuild's language server: diagnostics from the type checker as you type, hover with each name's type, completion, go-to-definition (into required files too), and the hint files above. offcut uses it for `.fb` files, inside the OS as well as outside, which means editing the compositor's configuration in the OS gets type errors before saving.

## Plugins

Builtins that aren't part of the core (regular expressions, file system helpers, string functions, math, option parsing) are plugins: shared objects loaded at start. In the OS they live in `/lib/fbuild` and load through ca's dynamic loader, `ca::dl`. Each plugin gives the type checker its builtins' signatures, so calls into a plugin are checked like any other.

## Running funcbuild inside the OS

`/bin/fbuild` runs in the OS with its plugins, and `/share/fbuild/demo.fb` is a small build that exercises it: parallel steps, staleness, reading and writing files, and shell commands, all with the programs of `/bin`.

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

Porting it pushed the kernel in useful ways. Plugins loaded through `ca::dl` needed file-backed `mmap`. It also needed `/proc/self/auxv`, `process_vm_readv` and `sched_getaffinity`. And funcbuild's live display, a tree of running commands with spinners and the last lines of each command's output, is drawn with escape sequences, which the kernel console interprets.

## Why it's everywhere

Creating a language for a tool is almost always a bad idea. It adds a syntax to learn and an implementation to maintain, for very little over a configuration format or a scripting language that already exists.

funcbuild wasn't created for the OS, though. It was a love project with mature ideas, one I already used every day, and adding it to another love project cost me nothing. The point was never to have a single syntax to remember. It was to use a tool I liked developing inside a project I liked building. And it already followed the rules the kernel follows: built on ca, no standard library, every error a `ca::result`, so it went in without being bent to fit.

It also made funcbuild better. Each embedder asked for something the build tool never needed: fragments and host operators for the shell, streams for process output, host objects and hint files for the editor. The language grew those features because a real program needed them, the same way the kernel pushed ca.

Next: what the kernel taught the library.
