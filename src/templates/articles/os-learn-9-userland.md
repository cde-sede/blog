# The programs that make it a system

*Part 9 of **Building an operating system, explained**, a series on writing an x86-64 operating system from scratch in C++.*

A kernel with nothing on top is a demo. It can run programs, but someone has to start them, keep them running, let a person sign in, and give that person something to type into. This part is about the programs that turn this kernel into a system you can work in: a **service manager** that runs as the very first process, a **login screen**, user accounts with their own disk space, a **shell**, an **editor**, and finally a real **C and C++ compiler** running inside the OS, able to build the OS's own programs.

## How a program starts

Before looking at specific programs, let's see what happens when *any* program starts, because it's less magical than it looks.

When a process calls `execve("/bin/ls", args, env)`, the kernel replaces the process's memory with the new program: it reads the ELF file (part 2), maps its segments, creates a fresh stack, and starts the program at its entry point. On that new stack, the kernel has laid out everything the program needs to know about how it was started:

<figure class="diagram">
<svg viewBox="0 0 760 360" role="img" aria-label="Initial stack of a new program: argc, argv pointers, null, environment pointers, null, auxiliary vector pairs, then the strings themselves">
<defs><marker id="m9a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<text x="20" y="22" class="small muted">the stack pointer at the first instruction</text>
<path d="M40,30 L40,44" class="line" marker-end="url(#m9a)"/>
<rect x="20" y="48" width="260" height="30" rx="3" class="accent"/><text x="150" y="68" text-anchor="middle" class="small">argc = 2</text>
<rect x="20" y="80" width="260" height="30" rx="3" class="primary"/><text x="150" y="100" text-anchor="middle" class="small">argv[0] → "ls"</text>
<rect x="20" y="112" width="260" height="30" rx="3" class="primary"/><text x="150" y="132" text-anchor="middle" class="small">argv[1] → "-l"</text>
<rect x="20" y="144" width="260" height="30" rx="3" class="box"/><text x="150" y="164" text-anchor="middle" class="small">0</text>
<rect x="20" y="176" width="260" height="30" rx="3" class="primary"/><text x="150" y="196" text-anchor="middle" class="small">envp[0] → "HOME=/home/ann"</text>
<rect x="20" y="208" width="260" height="30" rx="3" class="box"/><text x="150" y="228" text-anchor="middle" class="small">0</text>
<rect x="20" y="240" width="260" height="30" rx="3" class="accent"/><text x="150" y="260" text-anchor="middle" class="small">auxv: AT_PHDR, AT_ENTRY, AT_RANDOM...</text>
<rect x="20" y="272" width="260" height="30" rx="3" class="box"/><text x="150" y="292" text-anchor="middle" class="small">AT_NULL</text>
<rect x="20" y="304" width="260" height="44" rx="3" class="empty"/><text x="150" y="331" text-anchor="middle" class="small muted">the strings themselves</text>
<text x="310" y="68" class="small">how many arguments</text>
<text x="310" y="116" class="small">pointers to the argument strings</text>
<text x="310" y="196" class="small">pointers to "NAME=value" strings</text>
<text x="310" y="252" class="small">the auxiliary vector: (type, value) pairs:</text>
<text x="310" y="270" class="small">where the program's headers are, its entry,</text>
<text x="310" y="288" class="small">16 random bytes, the user ids...</text>
</svg>
<figcaption>What a new program finds on its stack: arguments, environment, and the kernel's notes.</figcaption>
</figure>

Normally, the C runtime reads this and calls `main(argc, argv, envp)`. In this system, every program starts on **ca's runtime** instead: its start routine reads the same values off the stack, allocates the thread-local storage with `mmap` and installs it, runs the global constructors, and calls `main`. That's all a program needs. Because it only relies on these Linux conventions, the same program files run on Linux unchanged.

Every program is a **static** executable: all the code it uses, including ca, is inside its own file, with no shared libraries to find at startup. The build puts each program into `/bin`: about 55 of them, the usual small tools (`ls`, `cat`, `rm`, `mount`, `kill`...), the system's own (`user`, `homes`, `install`, `insmod`), and the larger programs below. Test programs go into `/lib/tests`, so `/bin` lists only the system.

## Process 1: the service manager

After booting, the kernel starts exactly one program: `/bin/init`, which becomes **process 1**. Everything else descends from it. Its job is to bring the system up (mount disks, start background services, show the login screen), keep it running (restart what crashes, collect what exits), and bring it down cleanly at shutdown.

This system's process 1 is called **caim**. (caim and the editor dan are Gaelic words: a *caim* is an encircling prayer of protection, *dàn* a poem. I picked Gaelic at random to name programs.) It follows the model of **systemd**, Linux's most common service manager: everything it manages is a **unit**, described in a small text file.

### Units

Units live in `/etc/units` as ini files. Here's the one that shows the login screen:

```ini
# filename: /etc/units/console.service
[Unit]
Description=The login screen on the terminal; the shell it starts ends the session

[Service]
ExecStart=/bin/login
StandardInput=tty
Restart=always
RestartSec=100ms
```

It says: run `/bin/login` on the terminal, and whenever it exits, start it again 100 ms later. And here's one that mounts the compiler's partition, only if that disk is present:

```ini
# filename: /etc/units/usr.mount
[Unit]
Description=The toolchain's disk (gcc, binutils, musl), read-only
ConditionPathExists=/dev/disk/by-label/toolchain

[Mount]
What=/dev/disk/by-label/toolchain
Where=/usr
Type=ext2
Options=ro
```

caim knows three kinds of unit: **services** (programs to run), **mounts** (file systems to attach) and **targets** (named groups, like "the system is up", that other units attach to). Units declare relations: `Requires` (I need it; if it fails, I fail), `Wants` (start it too, but I don't depend on it), and `After`/`Before` (ordering only).

### Starting things in the right order, in parallel

To start a target, caim follows `Requires` and `Wants` to collect every unit it pulls in (the dependency closure), then starts them in an order that respects `After` and `Before`, in parallel wherever nothing constrains them. Here are the system's actual units, starting from the target reached at boot:

<figure class="diagram">
<svg viewBox="0 0 760 330" role="img" aria-label="The system's units: default.target requires multi-user.target and wants console-font and console; multi-user requires sysinit and wants proxy; sysinit requires run.mount and wants var.mount, usr.mount, home.service and logd.service">
<defs><marker id="m9b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="10" y="120" width="150" height="40" rx="6" class="accent"/><text x="85" y="145" text-anchor="middle" class="small">default.target</text>
<rect x="210" y="60" width="160" height="40" rx="6" class="accent"/><text x="290" y="85" text-anchor="middle" class="small">multi-user.target</text>
<rect x="210" y="190" width="160" height="40" rx="6" class="primary"/><text x="290" y="215" text-anchor="middle" class="small">console-font.service</text>
<rect x="210" y="240" width="160" height="40" rx="6" class="primary"/><text x="290" y="265" text-anchor="middle" class="small">console.service</text>
<rect x="410" y="20" width="140" height="40" rx="6" class="accent"/><text x="480" y="45" text-anchor="middle" class="small">sysinit.target</text>
<rect x="410" y="110" width="140" height="40" rx="6" class="primary"/><text x="480" y="135" text-anchor="middle" class="small">proxy.service</text>
<rect x="600" y="10" width="150" height="34" rx="6" class="box"/><text x="675" y="32" text-anchor="middle" class="small">run.mount</text>
<rect x="600" y="52" width="150" height="34" rx="6" class="box"/><text x="675" y="74" text-anchor="middle" class="small">var.mount</text>
<rect x="600" y="94" width="150" height="34" rx="6" class="box"/><text x="675" y="116" text-anchor="middle" class="small">usr.mount</text>
<rect x="600" y="136" width="150" height="34" rx="6" class="primary"/><text x="675" y="158" text-anchor="middle" class="small">home.service</text>
<rect x="600" y="178" width="150" height="34" rx="6" class="primary"/><text x="675" y="200" text-anchor="middle" class="small">logd.service</text>
<path d="M160,132 L206,86" class="line" marker-end="url(#m9b)"/>
<path d="M160,148 L206,206" class="line dashed" marker-end="url(#m9b)"/>
<path d="M160,152 L206,256" class="line dashed" marker-end="url(#m9b)"/>
<path d="M370,72 L406,46" class="line" marker-end="url(#m9b)"/>
<path d="M370,88 L406,126" class="line dashed" marker-end="url(#m9b)"/>
<path d="M550,32 L596,27" class="line" marker-end="url(#m9b)"/>
<path d="M550,38 L596,68" class="line dashed" marker-end="url(#m9b)"/>
<path d="M550,42 L596,110" class="line dashed" marker-end="url(#m9b)"/>
<path d="M550,46 L596,150" class="line dashed" marker-end="url(#m9b)"/>
<path d="M550,50 L596,192" class="line dashed" marker-end="url(#m9b)"/>
<text x="20" y="306" class="small">solid: Requires, dashed: Wants. Ordering: home.service after var.mount; sysinit.target after</text>
<text x="20" y="324" class="small">the mounts and home.service; console-font.service before console.service</text>
</svg>
<figcaption>The units the system starts at boot, and what pulls in what. The three mounts start together.</figcaption>
</figure>

If the dependencies form a cycle (A after B, B after A), caim breaks it by dropping units that are only *wanted*, and refuses the whole start if every unit in the cycle is *required*.

A service can also be `notify`: it tells caim when it's actually *ready* (for example, listening on its port) through a descriptor, so units ordered after it don't start too early.

### Knowing exactly when a service has stopped

Supervising a service means knowing when it's done. On classic Unix, that's surprisingly unreliable: a service can start a child and exit, and the child can detach itself from the process tree. Part 5 introduced the kernel feature that fixes this: **scopes**, boxes of processes that nobody can leave.

Each service starts in a new scope. A service is over when its main process has exited *and* its scope is empty, so a daemon that forks into the background can't escape supervision, and stopping a service reaches every process it started: first `SIGTERM` ("please stop"), then `SIGKILL` at the deadline. `Restart=` restarts a service that died, at most 5 times in 10 seconds, so a program that crashes at startup doesn't loop forever.

caim's whole event loop has exactly one blocking call, `ppoll`, which waits on everything at once: the scopes' descriptors, the services' output pipes, signals, timers.

### Logging

Every service's output is worth keeping. Each service's standard output and standard error go into a pipe whose read end caim holds:

<figure class="diagram">
<svg viewBox="0 0 760 260" role="img" aria-label="Logging: each service writes to a pipe; caim stamps lines with time and unit name, puts them in a 64 KiB ring, and logd reads them; when the ring fills, caim stops reading the pipes">
<defs><marker id="m9c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="20" y="30" width="140" height="40" rx="6" class="primary"/><text x="90" y="55" text-anchor="middle" class="small">proxy</text>
<rect x="20" y="90" width="140" height="40" rx="6" class="primary"/><text x="90" y="115" text-anchor="middle" class="small">home</text>
<rect x="20" y="150" width="140" height="40" rx="6" class="primary"/><text x="90" y="175" text-anchor="middle" class="small">login</text>
<path d="M160,50 L256,96" class="line" marker-end="url(#m9c)"/>
<path d="M160,110 L256,110" class="line" marker-end="url(#m9c)"/>
<path d="M160,170 L256,124" class="line" marker-end="url(#m9c)"/>
<text x="208" y="200" text-anchor="middle" class="small muted">one pipe each</text>
<rect x="260" y="70" width="180" height="80" rx="6" class="accent"/>
<text x="350" y="98" text-anchor="middle">caim</text>
<text x="350" y="118" text-anchor="middle" class="small">stamps each line with</text>
<text x="350" y="136" text-anchor="middle" class="small">the time and the unit</text>
<path d="M440,110 L476,110" class="line" marker-end="url(#m9c)"/>
<rect x="480" y="80" width="120" height="60" rx="6" class="box"/><text x="540" y="106" text-anchor="middle" class="small">ring</text><text x="540" y="124" text-anchor="middle" class="small muted">64 KiB</text>
<path d="M600,110 L636,110" class="line" marker-end="url(#m9c)"/>
<rect x="640" y="80" width="100" height="60" rx="6" class="primary"/><text x="690" y="106" text-anchor="middle" class="small">logd</text><text x="690" y="124" text-anchor="middle" class="small muted">the journal</text>
<text x="20" y="236" class="small">ring nearly full? caim stops reading the services' pipes: a flooding service is slowed down,</text>
<text x="20" y="254" class="small">instead of erasing everyone else's lines</text>
</svg>
<figcaption>The logging path: services can't forge the time or the name on their lines, and can't drown each other.</figcaption>
</figure>

A few properties come out of this design:

- caim stamps every line with the time and the unit's name, so a service **can't forge** either.
- `logd`, the one service that reads the log, can restart without losing anything: caim holds both ends of its pipe.
- When the ring is nearly full, caim stops reading the services' pipes. A service that floods the log then blocks on its own writes (**backpressure**): it's slowed down, instead of erasing everyone else's lines.
- Shutting down stops everything in reverse order, and `logd` last, so the journal records the shutdown's final lines.

<div class="keypoints">

In short

- A new program finds its arguments, environment and the kernel's notes on its stack; ca's runtime turns them into a call to `main`.
- Process 1, caim, starts units described in small files, in dependency order and in parallel.
- Each service lives in a scope, so caim always knows exactly when it has stopped.
- Logs are stamped by caim and flow through a bounded ring to logd, with backpressure on noisy services.

</div>

## Signing in

### The login screen

The login screen is a full-screen form drawn on the controlled screen (part 8): fields with a cursor, a list of users to click, a warning when Caps Lock is on, F2 to show the password, F9 and F10 to restart and power off.

![The login screen](images/os/login.png)

### Storing passwords without storing passwords

A system must check your password without keeping it. If the password file leaked, a list of passwords would be a disaster. So systems store a **hash** instead: the output of a one-way function. Checking a password means hashing what you typed and comparing the hashes. Two more ingredients make this safe:

- A **salt**: a random value stored with each hash and mixed into it. Two users with the same password get different hashes, and an attacker can't precompute one big table of hashes for common passwords.
- A **slow** hash: an attacker who steals the file will try billions of guesses. Hashing each guess 20,000 times makes every guess 20,000 times more expensive, while a single login only takes a moment.

<figure class="diagram">
<svg viewBox="0 0 760 200" role="img" aria-label="Password hashing: password and random salt go through PBKDF2 with 20,000 iterations of HMAC-SHA-256; the salt and the result are stored">
<defs><marker id="m9d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="20" y="30" width="150" height="44" rx="6" class="primary"/><text x="95" y="57" text-anchor="middle" class="small">the password</text>
<rect x="20" y="100" width="150" height="44" rx="6" class="primary"/><text x="95" y="127" text-anchor="middle" class="small">a random salt</text>
<path d="M170,52 L266,84" class="line" marker-end="url(#m9d)"/>
<path d="M170,122 L266,96" class="line" marker-end="url(#m9d)"/>
<rect x="270" y="50" width="220" height="80" rx="6" class="accent"/>
<text x="380" y="80" text-anchor="middle">PBKDF2</text>
<text x="380" y="102" text-anchor="middle" class="small">HMAC-SHA-256,</text>
<text x="380" y="120" text-anchor="middle" class="small">20,000 iterations</text>
<path d="M490,90 L556,90" class="line" marker-end="url(#m9d)"/>
<rect x="560" y="50" width="180" height="80" rx="6" class="box"/>
<text x="650" y="82" text-anchor="middle" class="small">stored: salt + hash</text>
<text x="650" y="102" text-anchor="middle" class="small mono">/var/shadow</text>
<text x="380" y="180" text-anchor="middle" class="small muted">checking a login: same salt, same function, compare the results</text>
</svg>
<figcaption>What the system keeps is a salted, deliberately slow hash, never the password.</figcaption>
</figure>

This system uses **PBKDF2-HMAC-SHA-256** with 20,000 iterations and a random salt, and stores the results in `/var/shadow`, on the `var` partition that rebuilding the system never touches. The SHA-256 and PBKDF2 code is checked against Python's standard implementation in the tests. Two more defences: an unknown user name takes the same time to reject as a wrong password (so timing doesn't reveal which accounts exist), and after a failure the form locks for 1, then 2, 4 and 8 seconds.

### Becoming the user

On success, the login process doesn't start a new process for the session. The **same process** drops its identity to the user's: it sets its groups, its user and group ids, the environment (`HOME`, `USER`, `SHELL`, `PATH`), the working directory, and then executes the user's shell or the compositor (F3 picks the session). Because it's the same process, it stays in the console service's scope. When the shell exits, the service restarts, and the login screen is back: that's what logging out means here.

### A home is a partition

Each user's **home directory is a disk partition of its own**. `user add NAME --home` adds a GPT partition named after the user to the system disk, formats it as ext2 (with a formatter whose output Linux's `e2fsck` accepts as clean), and mounts it on `/home/NAME`, in synchronous mode (part 6), so every write is on the disk when the call returns.

The partition is the record. At boot, a service mounts each home partition, and recreates any account missing from `/etc/passwd` from the partition's name and its owner. So users with homes survive a rebuild of the root partition, and even a reinstall.

## The shell

### What a shell does

A shell is a program that reads command lines and runs them. Running `ls -l` takes three system calls:

1. **`fork`**: the shell duplicates itself (cheaply, with copy-on-write, part 3).
2. **`execve`**: in the child, replace the program with `/bin/ls`, arguments `ls -l`.
3. **`wait4`**: in the parent, wait for the child to finish and collect its exit status.

A **pipeline** like `ls | grep txt` adds a **pipe**, a one-way channel the kernel provides: what one process writes into one end, another reads from the other. The shell creates the pipe, forks once per command, and in each child connects the pipe to standard output or standard input before calling `execve`:

<figure class="diagram">
<svg viewBox="0 0 760 230" role="img" aria-label="Pipeline: the shell creates a pipe, forks two children; ls writes into the pipe as its standard output, grep reads it as its standard input; the shell waits for both">
<defs><marker id="m9e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="280" y="10" width="200" height="50" rx="6" class="accent"/><text x="380" y="32" text-anchor="middle" class="small">the shell</text><text x="380" y="50" text-anchor="middle" class="small muted">pipe(), fork, fork, wait</text>
<path d="M320,60 L170,106" class="line" marker-end="url(#m9e)"/>
<path d="M440,60 L590,106" class="line" marker-end="url(#m9e)"/>
<text x="214" y="76" class="small muted">fork</text>
<text x="524" y="76" class="small muted">fork</text>
<rect x="60" y="110" width="200" height="60" rx="6" class="primary"/><text x="160" y="134" text-anchor="middle" class="small">child 1: execve ls</text><text x="160" y="154" text-anchor="middle" class="small muted">stdout = pipe's write end</text>
<rect x="500" y="110" width="200" height="60" rx="6" class="primary"/><text x="600" y="134" text-anchor="middle" class="small">child 2: execve grep</text><text x="600" y="154" text-anchor="middle" class="small muted">stdin = pipe's read end</text>
<path d="M260,140 L496,140" class="line accent-line" marker-end="url(#m9e)"/>
<rect x="320" y="124" width="120" height="32" rx="4" class="box"/><text x="380" y="145" text-anchor="middle" class="small">pipe</text>
<text x="380" y="206" text-anchor="middle" class="small muted">neither program knows about the other: each just reads or writes its standard streams</text>
</svg>
<figcaption>How a shell builds <code>ls | grep txt</code>: one pipe, two children.</figcaption>
</figure>

On top of that, a real shell handles variables, quoting, wildcards (`*.txt`), control flow (`if`, `for`), background jobs and job control (Ctrl+Z, `fg`, `bg`).

### fsh: a shell that speaks two languages

For a while the system's shell was `ush`, a POSIX shell I wrote for it: a parser, expansions, pattern matching, arithmetic, job control, traps, a line editor with history. Then it was replaced by **fsh**, which started as a copy of ush and adds funcbuild (part 10) *inside* the shell.

Ordinary command lines stay the default and behave exactly as in `sh`. A line becomes funcbuild when it starts with `@`, when it defines something (`NAME = EXPR`), or after a `|>`. And backticks are fsh command lines whose value is a **process**, not text: it only runs when asked.

```bash
# filename: fsh
@ `echo hello`                                # run it, show the value
p = `echo one; echo two | cat`                 # defined, not run
@ p.lines()                                    # run it now, as a list of lines
@ length(p.lines())
@ `sh -c 'exit 3'`.status()
n = 3
@ `echo {n} {n + 1}`                           # funcbuild values inside a command
printf 'b\na\nc\n' |> p -> filter(p.lines(), (l) -> l != "a")
printf 'x\ny\n' |> p -> p.lines() sh.| cat     # back to the shell with sh.|
```

Line by line: run a command and see its value; define `p` without running it; run it as a list of lines; count them; get an exit status as a number; put funcbuild values inside a command; filter a command's output with a function; and pass the result back to an ordinary shell pipe with `sh.|`.

`.lines()` is a lazy stream, fed while the process writes: taking the first line of an infinite `yes` stops after one line, and the process gets `SIGPIPE`. A type error in a funcbuild part is reported before any of the line runs.

fsh is `/bin/sh` in the OS, everyone's default shell, and the compositor's terminal. It also builds for Linux, as a static binary on ca's runtime.

## dan, the editor

**dan** is a *modal* editor, in the family of vi and Neovim: keys mean different things in different modes (one mode to move and act on text, one to type it). Its key bindings come from my Neovim configuration, and it has an Emacs side too (a command minibuffer with `M-x`, a kill ring, keyboard macros, compiling and jumping to errors).

![dan with the language server](images/os/dan-lsp.png)

It has an undo tree with swap files, splits and tabs, terminal buffers (a pseudo terminal, part 8) and floating terminals, and two kinds of language support worth explaining:

- **Syntax highlighting with tree-sitter.** Instead of coloring text with regular expressions, tree-sitter *parses* the file into a syntax tree as you type, updating it incrementally, and highlighting queries pick colors from the tree. Tree-sitter is a C library, so dan carries it along with a small shim providing the few C library functions it needs on top of ca's runtime.
- **An LSP client.** The Language Server Protocol splits "editor" from "language knowledge": a separate program, the *language server*, understands one language, and any editor talks to it through standard JSON messages.

<figure class="diagram">
<svg viewBox="0 0 760 210" role="img" aria-label="Language Server Protocol: the editor sends the file's changes and requests; the language server answers with diagnostics, completions and hover information">
<defs><marker id="m9f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="20" y="40" width="200" height="110" rx="8" class="primary"/>
<text x="120" y="88" text-anchor="middle">dan</text>
<text x="120" y="110" text-anchor="middle" class="small muted">the editor</text>
<rect x="540" y="40" width="200" height="110" rx="8" class="accent"/>
<text x="640" y="80" text-anchor="middle">fbuildd</text>
<text x="640" y="102" text-anchor="middle" class="small muted">funcbuild's</text>
<text x="640" y="120" text-anchor="middle" class="small muted">language server</text>
<path d="M220,70 L536,70" class="line" marker-end="url(#m9f)"/>
<text x="380" y="62" text-anchor="middle" class="small">"file changed", "complete here?", "what's this?"</text>
<path d="M540,120 L224,120" class="line" marker-end="url(#m9f)"/>
<text x="380" y="112" text-anchor="middle" class="small">errors, completions, types, renames</text>
<text x="380" y="190" text-anchor="middle" class="small muted">JSON messages over the server's standard input and output</text>
</svg>
<figcaption>LSP: the editor asks, a separate program that knows the language answers.</figcaption>
</figure>

dan supports diagnostics, completion, hover, signature help, renaming, code actions, formatting, inlay hints and references. The screenshot shows dan editing a funcbuild file with `fbuildd`, funcbuild's language server, running inside the OS.

dan's own scripting language is funcbuild again: its configuration file and its plugins are funcbuild scripts. It draws on the controlled screen inside the OS, and has terminal, desktop and web front ends outside it. Both dan and fsh started in the OS's tree and later moved into trees of their own.

funcbuild itself also runs inside the OS, as `/bin/fbuild` with its plugins in `/lib/fbuild`. Porting it is how the kernel got file-backed `mmap` and a few smaller calls.

<div class="keypoints">

In short

- Passwords are stored as salted, slow hashes; the login process becomes the user and executes the session.
- Each user's home is its own partition, which also serves as the account's record.
- A shell runs commands with fork, execve and wait, and builds pipelines out of kernel pipes.
- fsh mixes POSIX shell lines with funcbuild expressions; dan is a modal editor with tree-sitter and an LSP client.

</div>

## A compiler inside the OS

The last big step was a compiler. "Running GCC" sounds like one program, but it's a small pipeline of them:

<figure class="diagram">
<svg viewBox="0 0 760 210" role="img" aria-label="GCC pipeline: the gcc driver runs cc1plus to compile to assembly, as to assemble to an object file, and ld to link an executable">
<defs><marker id="m9g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="10" y="20" width="740" height="40" rx="6" class="accent"/>
<text x="380" y="45" text-anchor="middle" class="small">g++ hello.cpp -o hello: the driver, which vforks and runs each step</text>
<rect x="10" y="100" width="120" height="50" rx="6" class="box"/><text x="70" y="130" text-anchor="middle" class="small mono">hello.cpp</text>
<path d="M130,125 L166,125" class="line" marker-end="url(#m9g)"/>
<rect x="170" y="100" width="120" height="50" rx="6" class="primary"/><text x="230" y="122" text-anchor="middle" class="small">cc1plus</text><text x="230" y="140" text-anchor="middle" class="small muted">C++ → assembly</text>
<path d="M290,125 L326,125" class="line" marker-end="url(#m9g)"/>
<rect x="330" y="100" width="120" height="50" rx="6" class="primary"/><text x="390" y="122" text-anchor="middle" class="small">as</text><text x="390" y="140" text-anchor="middle" class="small muted">→ object file</text>
<path d="M450,125 L486,125" class="line" marker-end="url(#m9g)"/>
<rect x="490" y="100" width="120" height="50" rx="6" class="primary"/><text x="550" y="122" text-anchor="middle" class="small">ld</text><text x="550" y="140" text-anchor="middle" class="small muted">+ libraries</text>
<path d="M610,125 L646,125" class="line" marker-end="url(#m9g)"/>
<rect x="650" y="100" width="100" height="50" rx="6" class="box"/><text x="700" y="130" text-anchor="middle" class="small mono">hello</text>
<text x="380" y="190" text-anchor="middle" class="small muted">each step is a separate program, reading tens of megabytes from the disk</text>
</svg>
<figcaption>What "compiling hello world" means: four programs, run in sequence by the driver.</figcaption>
</figure>

### Building a compiler for another system

The toolchain is built from source: **GCC 16.2.0** (C and C++), **binutils 2.47** (the assembler, the linker and friends) and **musl 1.2.6** (a small C library, which GCC's own programs and the C programs it compiles need), every source pinned by its SHA-256 hash.

There's a subtlety in *where* a compiler runs versus *what* it produces. Compiler builders use three words: the **build** machine (where you compile the compiler), the **host** (where the compiler will run) and the **target** (what the compiler's output runs on). Here, I build on my Linux desktop a GCC whose host *and* target are the new OS (more precisely, `x86_64-linux-musl`, since the OS speaks Linux's ABI). That's called a **Canadian cross**, and it takes three rounds:

<figure class="diagram">
<svg viewBox="0 0 760 260" role="img" aria-label="Canadian cross: on the desktop, build a cross compiler with the desktop's compiler, use it to build musl, then a full cross GCC, then a native GCC for the OS">
<defs><marker id="m9h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="10" y="40" width="170" height="90" rx="6" class="box"/>
<text x="95" y="66" text-anchor="middle" class="small">desktop's compiler</text>
<text x="95" y="86" text-anchor="middle" class="small muted">runs on Linux,</text>
<text x="95" y="104" text-anchor="middle" class="small muted">makes Linux programs</text>
<path d="M180,85 L206,85" class="line" marker-end="url(#m9h)"/>
<rect x="210" y="40" width="170" height="90" rx="6" class="primary"/>
<text x="295" y="66" text-anchor="middle" class="small">1. binutils + C GCC</text>
<text x="295" y="86" text-anchor="middle" class="small muted">runs on the desktop,</text>
<text x="295" y="104" text-anchor="middle" class="small muted">makes musl programs</text>
<path d="M380,85 L406,85" class="line" marker-end="url(#m9h)"/>
<rect x="410" y="40" width="170" height="90" rx="6" class="primary"/>
<text x="495" y="66" text-anchor="middle" class="small">2. musl, then full GCC</text>
<text x="495" y="86" text-anchor="middle" class="small muted">with C++, still running</text>
<text x="495" y="104" text-anchor="middle" class="small muted">on the desktop</text>
<path d="M580,85 L606,85" class="line" marker-end="url(#m9h)"/>
<rect x="610" y="40" width="140" height="90" rx="6" class="accent"/>
<text x="680" y="66" text-anchor="middle" class="small">3. native GCC</text>
<text x="680" y="86" text-anchor="middle" class="small muted">runs in the OS,</text>
<text x="680" y="104" text-anchor="middle" class="small muted">makes OS programs</text>
<text x="380" y="176" text-anchor="middle" class="small">about half an hour from nothing; every program in the result is static, installed under /usr</text>
<text x="380" y="200" text-anchor="middle" class="small">the result is an ext2 image, written into the disk's toolchain partition</text>
<text x="380" y="224" text-anchor="middle" class="small muted">and mounted read-only at /usr by the usr.mount unit shown earlier</text>
</svg>
<figcaption>A Canadian cross: compilers building compilers, until one runs on the new system.</figcaption>
</figure>

### What the kernel needed

Surprisingly little, because months of making Linux programs run had already done the work. GCC needed:

- **`vfork`**, because the driver uses it to start each step. It's a cheaper `fork` where the parent pauses until the child calls `execve`.
- **`PT_INTERP`**: by default GCC produces *dynamically linked* programs, whose ELF header names a **dynamic loader** (`/lib/ld-musl-x86_64.so.1`) that the kernel must start first, to load the shared libraries and then jump to the program. The root links that path to musl's library on `/usr`.
- **`membarrier`**, a memory-barrier call that musl's code makes.
- And the idle-loop fix from part 4, which took hello world from 6.6 seconds to 0.18.

The toolchain test compiles a C program checking standard I/O, `malloc`, files, `fork`/`exec`/`wait`, pipes, `system()`, threads, thread-local storage, signals, `setjmp`, the math library and clocks (21 checks, which also pass on the host), both dynamically and statically linked. Then C++ with `std::map`, `std::thread` and exceptions.

### Building the OS's own programs, in the OS

GCC compiles C and C++, but this system's programs are built on ca, not on the standard libraries. So the build also installs an **SDK** (software development kit) into the root at `/lib/os`: ca's headers, the kernel's interface headers, the user libraries, ca compiled as libraries, ca's runtime, and two small commands:

```bash
os-c++ hello.cpp -o hello      # a static program on ca's runtime, no libc
os-module mod.cpp -o mod.so    # a kernel module, for insmod
```

So inside the OS you can build a ca program and run it, or build a **kernel module** and load it into the running kernel, which itself was compiled by a different compiler (clang, on the host). That works because GCC and clang follow the same C++ ABI (how classes are laid out, how functions are named in object files), and ca uses nothing from either compiler's C++ library. The test builds a module that uses a `ca::map` on the kernel heap and ca's formatting, loads it with parameters, unloads it, and checks that its destructor ran.

## The system installs itself

One last program closes the loop. `install DISK` writes the running system onto another disk, with the same layout the build uses: a GPT table; the boot partition with both boot loader stages and the kernel, copied from the disk the system booted from; the root's files copied one by one (with their permissions, owners, symbolic links and set-user-id bits); the toolchain partition copied whole; and an empty `var`. The new disk boots on its own, and it can install itself onto another disk in turn.

<div class="keypoints">

In short

- GCC is a pipeline of programs; it was built for the OS on the desktop, as a Canadian cross.
- The kernel only needed vfork, a dynamic loader, membarrier, and the idle fix, thanks to the Linux compatibility already in place.
- An SDK lets the OS build ca programs and kernel modules for itself.
- `install` copies the running system onto another disk, which then boots alone.

</div>

## What's left

caim can't be controlled at run time yet (no equivalent of `systemctl`: that's planned over the native channels), has no timers or socket activation, and reads its units once at boot. There's one console, no `su` or `sudo`, and accounts without a home partition are forgotten at reboot. The toolchain has no `make`, no debugger and no link-time optimization.

Next: funcbuild, the language that builds all of this and keeps showing up inside it.
