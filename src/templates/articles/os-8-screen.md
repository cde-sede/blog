# From a text console to a compositor

*Part 8 of a series on writing an x86-64 operating system from scratch in C++ on ca, my standard-library-free C++ library.*

The first thing the kernel ever drew was white text in the BIOS's 8x16 font on a black VESA framebuffer. Today the same screen shows a tiling compositor with rounded corners, soft shadows, animated desktops and terminals in an anti-aliased TrueType font with ligatures. This article covers the path between the two, and one design decision that runs through all of it: **full-screen programs don't talk to the screen through escape sequences**.

## The console

The console is a grid of cells drawn into the framebuffer, and it's more careful than it looks:

- **Writers only touch grids.** Code that prints (the kernel log, a process writing to the terminal) updates cell grids under a spinlock. A dedicated drawing thread then draws whatever changed, so many writes in quick succession become one drawing.
- **Drawing is a diff.** The thread compares the grid to what's currently shown and redraws only the cells that differ.
- **Double buffering.** On QEMU's standard VGA, the adapter's memory holds two frames. Each drawing replays the previous drawing's changes into the hidden buffer, draws there, then flips the display's start address, so the display only ever reads whole frames.
- **The mouse pointer is composited into each row** as the row goes out, so it's never erased and redrawn in separate passes (no flicker).

On **virtio-gpu**, which is what the QEMU setup uses by default, it's cleaner still. The console draws into guest memory the display doesn't read, then ends each drawing with one `TRANSFER_TO_HOST_2D` and one `RESOURCE_FLUSH` of the changed rectangle. The host only ever shows whole presents. The pointer is the device's hardware cursor, moved straight from the tablet's interrupt.

Mode changes happen at run time, through the display adapter rather than the BIOS: the `mode` command can switch to any resolution the adapter's memory allows, and the console reflows its text and sends `SIGWINCH`.

## Escape sequences: out, but not in

The console understands a reasonable subset of ECMA-48 and xterm sequences on *output*: cursor movement, erasing, inserting and deleting cells and rows, scroll regions, SGR attributes with 16, 256 and 24-bit color. That's what makes `ls --color` and build tools with progress bars work.

On *input*, there are no escape sequences, by design. Escape sequences on input are a 1970s serial-line encoding. On a real keyboard, the kernel knows exactly which key was pressed, and encoding "Up arrow" as `ESC [ A` only to have every program decode it again (and guess whether a lone `ESC` was the Escape key or the start of a sequence) is a loss of information.

So a program that wants keys asks for them. With the `TERMINAL_KEYS` request, raw reads return one 16-byte `os::input_event` per key pressed or repeated, with the key code and modifiers. Text programs that don't ask see ordinary bytes from the line discipline, and keys without a character are simply dropped.

## The controlled screen

For full-screen programs, the kernel offers something more direct than a terminal: a **controlled screen**. An `ioctl` on the terminal maps a screen into the calling process: a 128-byte header followed by rows of cells. A cell is 12 bytes:

```cpp
# filename: abi/screen.hpp
struct screen_cell final {
		using self = os::screen_cell;
		ca::u32 _character;     // a Unicode code point, 0 for blank
		ca::u32 _foreground;    // 0xRRGGBB, attributes in the top byte
		ca::u32 _background;    // 0xRRGGBB
}; // struct screen_cell

static_assert(sizeof(os::screen_cell) == 12U);
```

The program writes cells straight into that shared memory, then calls `SCREEN_FLUSH` with the rows it changed. The kernel diffs them against what's shown and draws the difference. The cursor's position and shape (underline, block, bar) are in the header. There's a pixel variant too, `SCREEN_CONTROL_PIXELS`, which maps a 32-bit framebuffer instead, and `SCREEN_FLUSH_AREA` flushes a rectangle of it.

While a program owns the screen, reads from the terminal return input events: keys with press, repeat and release, mouse buttons, motion (merged while unread), and the wheel, each with the pointer's position in pixels. Ctrl+C still works, and job control still works too: the screen is shown while the owner's process group is in the foreground. Press Ctrl+Z and the text console comes back; type `fg` and the program's last frame reappears.

How fast is it? Under KVM, an `ioctl` costs 0.3 µs, flushing just the cursor 0.4 µs, one row 0.9 µs, all rows 3.5 µs, and rewriting every cell on the screen 22 µs. Drawing tops out near 100 frames per second, capped by the scheduler's time slice rather than by the drawing itself.

The editor, the login screen and the compositor all use the controlled screen. None of them emits a single escape sequence.

## Pseudo terminals with screens

Pseudo terminals (`/dev/ptmx`, `/dev/pts/N`) work like Linux's for text. But they raised a question: what happens when a program running *inside* a pseudo terminal asks for a controlled screen?

It gets one, sized to the pseudo terminal's window. Its flushes go into a *snapshot* (header, cursor, cells or pixels) that the master side can map read-only. With the `PTY_PACKETS` mode, every read on the master returns a record: either text the slave wrote, or "the screen changed: these rows". The master side writes keys back as input events. Snapshots are copied under a sequence lock (the header's counter is odd while a copy is in progress), so the master can tell a torn frame and read it again.

This is what lets the editor run inside the compositor's windows with no special case: the editor takes a controlled screen as usual, and the compositor, which holds the master, reads the cells out of the snapshot.

## Fonts

For a long time the console had the BIOS's 8x16 bitmap font, and later PSF fonts (Terminus at three sizes). Then I wanted my usual terminal font, psudoFont Liga Mono, a TrueType font with programming ligatures (`->` becomes an arrow, `!=` becomes a slashed equals sign).

That needed three pieces, and they're split between user space and the kernel:

1. **Rasterizing** happens in user space. `user/lib/gfx` reads TrueType `glyf` outlines and renders them with an area-coverage anti-aliasing rasterizer. The kernel has no floating point (remember `-mgeneral-regs-only`), so it couldn't do this anyway. The `font` program rasterizes every glyph at the requested size and hands the kernel 8-bit coverage boxes, a code-point map, and the font's GSUB and GDEF tables.
2. **Shaping** (deciding which characters become a ligature) happens in the kernel, every time a row changes. The shaper is in `shared/opentype.hpp`, a header-only, integer-only GSUB engine that both the kernel and `gfx` compile. Each lookup has a bitmap of the glyphs that can start it, so a row costs about one bit test per glyph per lookup.
3. **Blending** happens in the kernel too: a ligature's glyph reaches over several cells, so each cell's pixels blend every glyph reaching over it, each in its own cell's color.

The shaper's output is checked against HarfBuzz, the reference implementation, on the host: 44,604 strings per font, 0 differences. The first screenshot in this series shows the result on the kernel console: arrows, `!=`, `===`, `<!--` and `|>` drawn as ligatures, from a kernel with no floating point.

A couple of details took a while to get right. A ligature breaks under the cursor (otherwise you can't see which character of `!=` you're on), as in the ghostty terminal. Runs are only shaped across cells of equal colors and attributes, so syntax highlighting splits ligatures correctly. And glyphs missing from the font fall back to drawn sprites (braille, so the build tool's spinner works, triangles, check marks) and then to Terminus.

![Ligatures in a compositor terminal](images/os/comp-fonts.png)

## The compositor

The compositor, `comp`, is a user program. It takes the console's pixel screen and draws everything else itself. Here's what it does, roughly in the order it was built:

- **A tiling window manager**: a grid of virtual desktops (3x2 by default), each with its own layout (master-stack, dwindle, monocle, or floating). Windows can float above the tiles, be pinned to every desktop, or go fullscreen. Rules match windows by program and title.
- **Two kinds of client.** *Wrapped* clients are ordinary programs on a pseudo terminal: the shell, the editor, anything. `comp` runs a terminal emulator (the one from the editor, moved into a shared library) and draws its cells, or reads the controlled screen's snapshot directly. *Native* clients speak the compositor's own protocol (below).
- **Looks**: rounded corners, borders, soft shadows from cached 9-slice tiles, per-window opacity, alpha-blended clients, and eased animations for opening, closing, moving and sliding between desktops.
- **A bar** with the desktop grid as a mini-map, the layout, the focused window's title and a clock. Title bars with a close button. Drag a title to move a window, drag an edge to resize it.
- **An overview** of the desktop grid, and a **runner**, a fuzzy launcher for programs and the compositor's actions that also does integer arithmetic.

![Two tiled shells](images/os/comp-tiled.png)

![The overview of the desktop grid](images/os/comp-overview.png)

![The runner](images/os/comp-runner.png)

### Damage and presents

Drawing is damage-driven. Every change marks a rectangle (up to 32 of them, merged when that's cheap). Each frame repaints those rectangles in full, background, tiles, floating windows, bar and overview, into the screen's memory, then calls one `SCREEN_FLUSH_AREA` per rectangle.

The pace comes from the display. The kernel counts every drawing that actually reaches the display (on virtio-gpu, when the flush is acknowledged) and exposes it as a descriptor that becomes readable on each new present. `comp` waits on it before starting the next frame. That's a vsync without any vsync hardware, and it means the compositor never draws frames nobody will see.

### The native protocol

Native clients connect through the kernel's **channels** from part 5. The compositor registers a service at `/run/comp-UID` and puts its path in children's environment. A client sends buffers as `memfd` descriptors moved inside a message. `comp` maps them read-only and composes straight from them. When a commit arrives, the previous buffer is released immediately, since the kernel has already copied it at the flush. The client gets a *frame* event after the present that showed its commit, and a *configure* event on every size, state or focus change.

The paint program from the first article is a native client. So is the runner.

### Configured in funcbuild

Like the proxy, the compositor's configuration is a funcbuild script. `comp` runs it with an embedded interpreter, copies out the globals it understands (`settings`, `desktops`, `bindings`, `rules`, `autostart`), and frees the interpreter. Here's a piece of the default:

```fbuild
# filename: /share/comp/default.fb
require([/share/comp/comp.fb])

settings = {
	columns: 3, rows: 2, mod: "super",
	gaps: 8, outer_gaps: 10, border: 2, radius: 8, shadow: 14, shadow_color: "#90000000",
	active: "#6bb5ff", inactive: "#3a4252",
	animations: true, duration: 160,
	terminal_font: "/share/fonts/psudoFontLigaMono-Regular.ttf", terminal_size: 16,
	terminal: "fsh"
}

desktops = List<
	Desktop("tiling", "master_stack"), Desktop("tiling", "master_stack"), Desktop("tiling", "dwindle"),
	Desktop("tiling", "master_stack"), Desktop("tiling", "monocle"), Desktop("floating", "")
>

bindings = List<
	Bind("mod+r", "exec", "runner"),
	Bind("mod+h", "focus", "left"), Bind("mod+l", "focus", "right"),
	Bind("mod+shift+h", "move", "left"), Bind("mod+shift+l", "move", "right"),
	Bind("mod+Tab", "overview", "")
>

rules = List<
	Rule("cells", "", { float: true, width: 660, height: 440 })
>
```

`/share/comp/comp.fb` declares the types (`Desktop`, `Bind`, `Rule`), so a typo in a setting is a type error with a line and column, reported before anything changes. `comp --check FILE` runs the same check, and runs on the host too. `reload` (a key binding, or `compctl reload`) re-runs the file and keeps the old configuration if the new one fails.

### Testing a compositor

`compctl` talks to a second channel service and can list windows with their exact rectangles, dispatch any action, reload, or quit. That's what makes the compositor testable from a script: open windows, send keys, and check that `compctl windows` reports the rectangles a master-stack layout should produce, to the pixel. The test scripts drive the virtual tablet for clicks and drags, and the screenshots in this article are from those runs. Animations are turned off in tests, so frames are deterministic.

## What's left

virtio-gpu is 2D only, with one display. There's no USB, so the pointer is a virtio tablet. The fonts have no hinting (stems are a little soft at 16 px), no italic, no GPOS (so no mark positioning), and no fallback by family name. The compositor has no clipboard between windows, no notifications and no lock screen, and its native protocol has no popups or subsurfaces. In QEMU's software emulation, a full-screen repaint costs about a frame.

Next time: the rest of userland, from process 1 to a C++ compiler running inside the OS.
