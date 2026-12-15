# From pixels to windows

*Part 8 of **Building an operating system, explained**, a series on writing an x86-64 operating system from scratch in C++.*

The first thing this kernel ever drew was white text in the BIOS's blocky 8x16 font, on a black screen. Today the same screen shows a tiling desktop with rounded corners, soft shadows, animated workspaces and terminals in a smooth TrueType font with ligatures. This part follows the path between the two, starting from what a screen looks like to software: a block of memory.

Along the way, it covers how text consoles and terminals work (and a 1970s convention this system deliberately doesn't use for input), how fonts become pixels, and what a compositor does.

## A screen is a block of memory

Part 2 ended with the boot loader asking the BIOS for a **linear framebuffer**: a region of memory where each pixel of the screen is 4 bytes, row after row. Write to that memory, and the screen changes. That's the entire interface.

<figure class="diagram">
<svg viewBox="0 0 760 270" role="img" aria-label="Framebuffer: the pixel at x, y is at base plus y times pitch plus x times 4; each pixel is blue, green, red and an unused byte">
<text x="20" y="22" class="small muted">the screen, 1024 pixels wide</text>
<g>
<rect x="20" y="32" width="300" height="200" rx="4" class="box"/>
<line x1="20" y1="72" x2="320" y2="72" class="grid"/>
<line x1="20" y1="112" x2="320" y2="112" class="grid"/>
<line x1="20" y1="152" x2="320" y2="152" class="grid"/>
<line x1="20" y1="192" x2="320" y2="192" class="grid"/>
<rect x="200" y="112" width="20" height="40" class="accent"/>
<text x="210" y="172" text-anchor="middle" class="small">(x, y)</text>
</g>
<text x="360" y="60" class="small">byte address of pixel (x, y):</text>
<text x="360" y="88" class="mono">base + y × pitch + x × 4</text>
<text x="360" y="118" class="small muted">pitch: the bytes per row, at least 1024 × 4</text>
<text x="360" y="160" class="small">one pixel, 4 bytes:</text>
<rect x="360" y="172" width="80" height="36" rx="3" class="primary"/><text x="400" y="195" text-anchor="middle" class="small">blue</text>
<rect x="440" y="172" width="80" height="36" rx="3" class="primary"/><text x="480" y="195" text-anchor="middle" class="small">green</text>
<rect x="520" y="172" width="80" height="36" rx="3" class="primary"/><text x="560" y="195" text-anchor="middle" class="small">red</text>
<rect x="600" y="172" width="80" height="36" rx="3" class="empty"/><text x="640" y="195" text-anchor="middle" class="small muted">unused</text>
<text x="360" y="236" class="small muted">so 0x00ff8800 is orange: red ff, green 88, blue 00</text>
</svg>
<figcaption>A linear framebuffer: every pixel at a computable address.</figcaption>
</figure>

Later, the kernel drives the graphics hardware directly (QEMU's standard VGA, or **virtio-gpu**, a graphics device designed for virtual machines) and can switch to any resolution at run time, without the BIOS. But the model stays the same: pixels in memory.

## The text console

### Drawing a character

To show text, the kernel needs a **font**: a picture of each character. The simplest kind is a **bitmap font**, where each character (a *glyph*) is a small grid of on/off pixels. The BIOS font that the boot loader saved is 8 pixels wide and 16 tall, one byte per row, each bit a pixel:

<figure class="diagram">
<svg viewBox="0 0 760 250" role="img" aria-label="The letter A in the 8 by 16 BIOS font: one byte per row, each bit a pixel">
<rect x="60" y="20" width="12" height="12" class="box"/>
<rect x="73" y="20" width="12" height="12" class="box"/>
<rect x="86" y="20" width="12" height="12" class="box"/>
<rect x="99" y="20" width="12" height="12" class="box"/>
<rect x="112" y="20" width="12" height="12" class="box"/>
<rect x="125" y="20" width="12" height="12" class="box"/>
<rect x="138" y="20" width="12" height="12" class="box"/>
<rect x="151" y="20" width="12" height="12" class="box"/>
<text x="178" y="30" class="mono small">00000000</text>
<text x="268" y="30" class="mono small muted">0x00</text>
<rect x="60" y="33" width="12" height="12" class="box"/>
<rect x="73" y="33" width="12" height="12" class="box"/>
<rect x="86" y="33" width="12" height="12" class="box"/>
<rect x="99" y="33" width="12" height="12" class="box"/>
<rect x="112" y="33" width="12" height="12" class="box"/>
<rect x="125" y="33" width="12" height="12" class="box"/>
<rect x="138" y="33" width="12" height="12" class="box"/>
<rect x="151" y="33" width="12" height="12" class="box"/>
<text x="178" y="43" class="mono small">00000000</text>
<text x="268" y="43" class="mono small muted">0x00</text>
<rect x="60" y="46" width="12" height="12" class="box"/>
<rect x="73" y="46" width="12" height="12" class="box"/>
<rect x="86" y="46" width="12" height="12" class="box"/>
<rect x="99" y="46" width="12" height="12" class="bar"/>
<rect x="112" y="46" width="12" height="12" class="box"/>
<rect x="125" y="46" width="12" height="12" class="box"/>
<rect x="138" y="46" width="12" height="12" class="box"/>
<rect x="151" y="46" width="12" height="12" class="box"/>
<text x="178" y="56" class="mono small">00010000</text>
<text x="268" y="56" class="mono small muted">0x10</text>
<rect x="60" y="59" width="12" height="12" class="box"/>
<rect x="73" y="59" width="12" height="12" class="box"/>
<rect x="86" y="59" width="12" height="12" class="bar"/>
<rect x="99" y="59" width="12" height="12" class="bar"/>
<rect x="112" y="59" width="12" height="12" class="bar"/>
<rect x="125" y="59" width="12" height="12" class="box"/>
<rect x="138" y="59" width="12" height="12" class="box"/>
<rect x="151" y="59" width="12" height="12" class="box"/>
<text x="178" y="69" class="mono small">00111000</text>
<text x="268" y="69" class="mono small muted">0x38</text>
<rect x="60" y="72" width="12" height="12" class="box"/>
<rect x="73" y="72" width="12" height="12" class="bar"/>
<rect x="86" y="72" width="12" height="12" class="bar"/>
<rect x="99" y="72" width="12" height="12" class="box"/>
<rect x="112" y="72" width="12" height="12" class="bar"/>
<rect x="125" y="72" width="12" height="12" class="bar"/>
<rect x="138" y="72" width="12" height="12" class="box"/>
<rect x="151" y="72" width="12" height="12" class="box"/>
<text x="178" y="82" class="mono small">01101100</text>
<text x="268" y="82" class="mono small muted">0x6c</text>
<rect x="60" y="85" width="12" height="12" class="bar"/>
<rect x="73" y="85" width="12" height="12" class="bar"/>
<rect x="86" y="85" width="12" height="12" class="box"/>
<rect x="99" y="85" width="12" height="12" class="box"/>
<rect x="112" y="85" width="12" height="12" class="box"/>
<rect x="125" y="85" width="12" height="12" class="bar"/>
<rect x="138" y="85" width="12" height="12" class="bar"/>
<rect x="151" y="85" width="12" height="12" class="box"/>
<text x="178" y="95" class="mono small">11000110</text>
<text x="268" y="95" class="mono small muted">0xc6</text>
<rect x="60" y="98" width="12" height="12" class="bar"/>
<rect x="73" y="98" width="12" height="12" class="bar"/>
<rect x="86" y="98" width="12" height="12" class="box"/>
<rect x="99" y="98" width="12" height="12" class="box"/>
<rect x="112" y="98" width="12" height="12" class="box"/>
<rect x="125" y="98" width="12" height="12" class="bar"/>
<rect x="138" y="98" width="12" height="12" class="bar"/>
<rect x="151" y="98" width="12" height="12" class="box"/>
<text x="178" y="108" class="mono small">11000110</text>
<text x="268" y="108" class="mono small muted">0xc6</text>
<rect x="60" y="111" width="12" height="12" class="bar"/>
<rect x="73" y="111" width="12" height="12" class="bar"/>
<rect x="86" y="111" width="12" height="12" class="bar"/>
<rect x="99" y="111" width="12" height="12" class="bar"/>
<rect x="112" y="111" width="12" height="12" class="bar"/>
<rect x="125" y="111" width="12" height="12" class="bar"/>
<rect x="138" y="111" width="12" height="12" class="bar"/>
<rect x="151" y="111" width="12" height="12" class="box"/>
<text x="178" y="121" class="mono small">11111110</text>
<text x="268" y="121" class="mono small muted">0xfe</text>
<rect x="60" y="124" width="12" height="12" class="bar"/>
<rect x="73" y="124" width="12" height="12" class="bar"/>
<rect x="86" y="124" width="12" height="12" class="box"/>
<rect x="99" y="124" width="12" height="12" class="box"/>
<rect x="112" y="124" width="12" height="12" class="box"/>
<rect x="125" y="124" width="12" height="12" class="bar"/>
<rect x="138" y="124" width="12" height="12" class="bar"/>
<rect x="151" y="124" width="12" height="12" class="box"/>
<text x="178" y="134" class="mono small">11000110</text>
<text x="268" y="134" class="mono small muted">0xc6</text>
<rect x="60" y="137" width="12" height="12" class="bar"/>
<rect x="73" y="137" width="12" height="12" class="bar"/>
<rect x="86" y="137" width="12" height="12" class="box"/>
<rect x="99" y="137" width="12" height="12" class="box"/>
<rect x="112" y="137" width="12" height="12" class="box"/>
<rect x="125" y="137" width="12" height="12" class="bar"/>
<rect x="138" y="137" width="12" height="12" class="bar"/>
<rect x="151" y="137" width="12" height="12" class="box"/>
<text x="178" y="147" class="mono small">11000110</text>
<text x="268" y="147" class="mono small muted">0xc6</text>
<rect x="60" y="150" width="12" height="12" class="bar"/>
<rect x="73" y="150" width="12" height="12" class="bar"/>
<rect x="86" y="150" width="12" height="12" class="box"/>
<rect x="99" y="150" width="12" height="12" class="box"/>
<rect x="112" y="150" width="12" height="12" class="box"/>
<rect x="125" y="150" width="12" height="12" class="bar"/>
<rect x="138" y="150" width="12" height="12" class="bar"/>
<rect x="151" y="150" width="12" height="12" class="box"/>
<text x="178" y="160" class="mono small">11000110</text>
<text x="268" y="160" class="mono small muted">0xc6</text>
<rect x="60" y="163" width="12" height="12" class="bar"/>
<rect x="73" y="163" width="12" height="12" class="bar"/>
<rect x="86" y="163" width="12" height="12" class="box"/>
<rect x="99" y="163" width="12" height="12" class="box"/>
<rect x="112" y="163" width="12" height="12" class="box"/>
<rect x="125" y="163" width="12" height="12" class="bar"/>
<rect x="138" y="163" width="12" height="12" class="bar"/>
<rect x="151" y="163" width="12" height="12" class="box"/>
<text x="178" y="173" class="mono small">11000110</text>
<text x="268" y="173" class="mono small muted">0xc6</text>
<rect x="60" y="176" width="12" height="12" class="box"/>
<rect x="73" y="176" width="12" height="12" class="box"/>
<rect x="86" y="176" width="12" height="12" class="box"/>
<rect x="99" y="176" width="12" height="12" class="box"/>
<rect x="112" y="176" width="12" height="12" class="box"/>
<rect x="125" y="176" width="12" height="12" class="box"/>
<rect x="138" y="176" width="12" height="12" class="box"/>
<rect x="151" y="176" width="12" height="12" class="box"/>
<text x="178" y="186" class="mono small">00000000</text>
<text x="268" y="186" class="mono small muted">0x00</text>
<rect x="60" y="189" width="12" height="12" class="box"/>
<rect x="73" y="189" width="12" height="12" class="box"/>
<rect x="86" y="189" width="12" height="12" class="box"/>
<rect x="99" y="189" width="12" height="12" class="box"/>
<rect x="112" y="189" width="12" height="12" class="box"/>
<rect x="125" y="189" width="12" height="12" class="box"/>
<rect x="138" y="189" width="12" height="12" class="box"/>
<rect x="151" y="189" width="12" height="12" class="box"/>
<text x="178" y="199" class="mono small">00000000</text>
<text x="268" y="199" class="mono small muted">0x00</text>
<rect x="60" y="202" width="12" height="12" class="box"/>
<rect x="73" y="202" width="12" height="12" class="box"/>
<rect x="86" y="202" width="12" height="12" class="box"/>
<rect x="99" y="202" width="12" height="12" class="box"/>
<rect x="112" y="202" width="12" height="12" class="box"/>
<rect x="125" y="202" width="12" height="12" class="box"/>
<rect x="138" y="202" width="12" height="12" class="box"/>
<rect x="151" y="202" width="12" height="12" class="box"/>
<text x="178" y="212" class="mono small">00000000</text>
<text x="268" y="212" class="mono small muted">0x00</text>
<rect x="60" y="215" width="12" height="12" class="box"/>
<rect x="73" y="215" width="12" height="12" class="box"/>
<rect x="86" y="215" width="12" height="12" class="box"/>
<rect x="99" y="215" width="12" height="12" class="box"/>
<rect x="112" y="215" width="12" height="12" class="box"/>
<rect x="125" y="215" width="12" height="12" class="box"/>
<rect x="138" y="215" width="12" height="12" class="box"/>
<rect x="151" y="215" width="12" height="12" class="box"/>
<text x="178" y="225" class="mono small">00000000</text>
<text x="268" y="225" class="mono small muted">0x00</text>
<text x="420" y="70" class="small">16 rows of 8 bits: 16 bytes per character,</text>
<text x="420" y="92" class="small">256 characters: 4 KiB for the whole font</text>
<text x="420" y="134" class="small">to draw it, each 1 bit becomes a pixel</text>
<text x="420" y="156" class="small">in the foreground color, each 0 bit a</text>
<text x="420" y="178" class="small">pixel in the background color</text>
</svg>
<figcaption>The letter A in the VGA BIOS font: a bitmap glyph is just bits.</figcaption>
</figure>

Drawing the letter at a position means: for each of its 16 rows, for each of the 8 bits, write the foreground color or the background color into the framebuffer. The screen then becomes a **grid of cells**: 1024x768 pixels with 8x16 glyphs is 128 columns by 48 rows. Each cell holds a character and its colors.

### Drawing only what changed

Redrawing the whole screen for every character printed would be slow. The console does better:

- **Writers only touch grids.** Code that prints (the kernel log, a program writing to the terminal) updates the cell grid, under a lock. A dedicated drawing thread then draws, so a burst of writes becomes one drawing.
- **Drawing is a diff.** The drawing thread compares the grid with what's currently on screen and redraws only the cells that differ.

<figure class="diagram">
<svg viewBox="0 0 760 210" role="img" aria-label="Diff drawing: the new grid is compared with what is shown; only differing cells are redrawn">
<defs><marker id="m8a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<text x="130" y="22" text-anchor="middle" class="small muted">shown on screen</text>
<text x="630" y="22" text-anchor="middle" class="small muted">the grid, after a write</text>
<g class="mono">
<text x="30" y="60" class="mono">$ ls</text>
<text x="30" y="90" class="mono">bin  etc  home</text>
<text x="30" y="120" class="mono">$ _</text>
<text x="530" y="60" class="mono">$ ls</text>
<text x="530" y="90" class="mono">bin  etc  home</text>
</g>
<rect x="20" y="38" width="220" height="96" rx="4" class="empty"/>
<rect x="520" y="38" width="220" height="96" rx="4" class="empty"/>
<rect x="546" y="104" width="42" height="22" rx="2" class="accent" fill-opacity="0.6"/>
<text x="530" y="120" class="mono">$ pwd_</text>
<path d="M250,86 L506,86" class="line" marker-end="url(#m8a)"/>
<text x="380" y="76" text-anchor="middle" class="small">compare cell by cell</text>
<text x="380" y="166" text-anchor="middle" class="small">only the highlighted cells are drawn again: 4 cells instead of 6,144</text>
<text x="380" y="190" text-anchor="middle" class="small muted">(128 columns × 48 rows)</text>
</svg>
<figcaption>The console redraws the difference between what's shown and what should be.</figcaption>
</figure>

### Tearing, and how to avoid it

The display reads the framebuffer continuously, row by row, about 60 times a second. If you change the picture while it's halfway through reading it, the screen briefly shows the top of the new picture and the bottom of the old one. That's **tearing**.

The classic cure is **double buffering**: draw into a hidden buffer, then switch which buffer the display reads, in one step, so it only ever reads complete pictures.

<figure class="diagram">
<svg viewBox="0 0 760 220" role="img" aria-label="Double buffering: draw into the hidden back buffer while the display reads the front buffer, then flip">
<defs><marker id="m8b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="60" y="40" width="200" height="120" rx="6" class="primary"/>
<text x="160" y="92" text-anchor="middle">buffer A</text>
<text x="160" y="114" text-anchor="middle" class="small">shown (front)</text>
<rect x="500" y="40" width="200" height="120" rx="6" class="accent"/>
<text x="600" y="92" text-anchor="middle">buffer B</text>
<text x="600" y="114" text-anchor="middle" class="small">being drawn (back)</text>
<text x="160" y="24" text-anchor="middle" class="small muted">the display reads this one</text>
<text x="600" y="24" text-anchor="middle" class="small muted">the console draws here</text>
<path d="M500,100 L264,100" class="line dashed" marker-end="url(#m8b)"/>
<text x="380" y="90" text-anchor="middle" class="small">flip: swap roles</text>
<text x="380" y="196" text-anchor="middle" class="small">the display only ever sees finished pictures</text>
</svg>
<figcaption>Double buffering: draw out of sight, then switch.</figcaption>
</figure>

On QEMU's standard VGA, the adapter's memory holds two full frames. Each drawing replays the previous drawing's changes into the hidden frame (so both stay up to date), draws the new changes there, then changes the display's start address to flip.

On **virtio-gpu**, which the system uses by default, it's cleaner still. The console draws in ordinary memory that the display never reads, then ends each drawing with two commands to the device: "copy this rectangle to your screen" and "show it". The host only ever displays whole updates. The mouse pointer is the device's own *hardware cursor*, which the kernel moves straight from the tablet's interrupt, without redrawing anything.

<div class="keypoints">

In short

- A framebuffer is memory where each pixel has an address; changing the memory changes the screen.
- A bitmap font is a small grid of bits per character; the console is a grid of cells drawn with it.
- The console only redraws cells that changed, and draws out of sight before showing, to avoid tearing.

</div>

## Terminals and escape sequences

A **terminal** is, historically, a physical device: a keyboard and a screen (or printer) connected to a computer by a serial line, sending and receiving bytes. Programs today still talk to the console as if it were one: they read bytes from the keyboard and write bytes to the screen. Between them sits the kernel's **line discipline**, which implements line editing (backspace works before you press Enter), echoes what you type, and turns Ctrl+C into a signal.

How does a program write in red, move the cursor, or clear the screen, if all it can send is bytes? With **escape sequences**: special byte strings starting with the Escape character (byte 27, written `ESC`), which the terminal interprets as commands instead of text. For example:

| Bytes | Meaning |
|---|---|
| `ESC [ 3 1 m` | following text in red |
| `ESC [ 0 m` | back to normal |
| `ESC [ 2 J` | clear the screen |
| `ESC [ 1 0 ; 5 H` | move the cursor to row 10, column 5 |

The console understands a good subset of these standard sequences (ECMA-48 and xterm's additions) on **output**: cursor movement, erasing, inserting and deleting, scroll regions, and colors in 16, 256 and 24-bit flavors. That's what makes colored `ls` and build tools with progress bars work.

### No escape sequences on input

Keys go the other way, and traditionally they use escape sequences too: the Up arrow arrives as the three bytes `ESC [ A`, F1 as `ESC O P`, and every program decodes them again. That has a well-known flaw: the Escape key *alone* also sends `ESC`. When a program receives `ESC`, it can't know whether you pressed Escape or whether the rest of an arrow key is on its way, so it waits a little and guesses.

<figure class="diagram">
<svg viewBox="0 0 760 190" role="img" aria-label="Ambiguity: the Escape key and the Up arrow both start with byte 27; the program must wait and guess">
<text x="20" y="30" class="small">you press Escape:</text>
<rect x="200" y="12" width="70" height="30" rx="3" class="accent"/><text x="235" y="32" text-anchor="middle" class="small mono">ESC</text>
<text x="20" y="80" class="small">you press Up:</text>
<rect x="200" y="62" width="70" height="30" rx="3" class="accent"/><text x="235" y="82" text-anchor="middle" class="small mono">ESC</text>
<rect x="272" y="62" width="50" height="30" rx="3" class="box"/><text x="297" y="82" text-anchor="middle" class="small mono">[</text>
<rect x="324" y="62" width="50" height="30" rx="3" class="box"/><text x="349" y="82" text-anchor="middle" class="small mono">A</text>
<text x="420" y="30" class="small">the program sees ESC and must decide:</text>
<text x="420" y="50" class="small">is more coming? It waits, then guesses.</text>
<line x1="20" y1="116" x2="740" y2="116" class="grid"/>
<text x="20" y="146" class="small">with key events, each key is one record with its own code:</text>
<rect x="420" y="128" width="150" height="30" rx="3" class="primary"/><text x="495" y="148" text-anchor="middle" class="small">key: Escape</text>
<rect x="580" y="128" width="150" height="30" rx="3" class="primary"/><text x="655" y="148" text-anchor="middle" class="small">key: Up</text>
<text x="20" y="180" class="small muted">no ambiguity, no waiting, and modifiers (Shift, Ctrl...) come with every key</text>
</svg>
<figcaption>Escape sequences on input lose information that the kernel already has.</figcaption>
</figure>

On a real keyboard, the kernel knows exactly which key was pressed. Encoding it as bytes only to have every program decode it again is a loss of information, for compatibility with serial lines from the 1970s. So in this system, there are **no escape sequences on input**, by design. A program that wants keys asks for them, and then each read returns 16-byte **input events**, one per key pressed or repeated, with the key's code and the modifiers held. Programs that don't ask keep reading ordinary text from the line discipline, and keys that produce no character are simply not delivered to them.

## The controlled screen

Escape sequences also make full-screen programs (an editor, say) awkward on the *output* side: to show a screen, the program has to serialize it into a stream of cursor movements and color changes, and the terminal has to parse it back into a grid. Both sides really want the same thing: a grid of cells.

So the kernel offers full-screen programs something more direct, a **controlled screen**. One request on the terminal **maps the screen's cell grid into the program's memory**: a 128-byte header (size, cursor position and shape...) followed by rows of cells. Each cell is 12 bytes:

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

<figure class="diagram">
<svg viewBox="0 0 760 232" role="img" aria-label="Controlled screen: the program writes cells into memory shared with the kernel, then flushes changed rows; the kernel diffs and draws; input comes back as events">
<defs><marker id="m8c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="20" y="40" width="190" height="80" rx="6" class="primary"/>
<text x="115" y="72" text-anchor="middle">the editor</text>
<text x="115" y="94" text-anchor="middle" class="small muted">ring 3</text>
<rect x="285" y="30" width="190" height="100" rx="6" class="accent"/>
<text x="380" y="56" text-anchor="middle" class="small">shared memory</text>
<text x="380" y="78" text-anchor="middle" class="small">header + rows of cells</text>
<text x="380" y="100" text-anchor="middle" class="small muted">mapped in both</text>
<rect x="550" y="40" width="190" height="80" rx="6" class="box"/>
<text x="645" y="72" text-anchor="middle">the kernel</text>
<text x="645" y="94" text-anchor="middle" class="small muted">diffs, draws</text>
<path d="M210,66 L281,66" class="line" marker-end="url(#m8c)"/>
<text x="245" y="58" text-anchor="middle" class="small">writes</text>
<path d="M475,66 L546,66" class="line" marker-end="url(#m8c)"/>
<text x="510" y="58" text-anchor="middle" class="small">reads</text>
<path d="M150,120 L150,156 L610,156 L610,124" class="line dashed" marker-end="url(#m8c)"/>
<text x="380" y="148" text-anchor="middle" class="small">SCREEN_FLUSH: "rows 3 to 5 changed"</text>
<path d="M690,120 L690,214 L70,214 L70,124" class="line" marker-end="url(#m8c)"/>
<text x="380" y="206" text-anchor="middle" class="small">reads return input events: keys, mouse buttons, motion, wheel</text>
</svg>
<figcaption>A program and the kernel share the grid. No serializing, no parsing.</figcaption>
</figure>

The program writes cells straight into that shared memory, then makes one call, `SCREEN_FLUSH`, naming the rows it changed. The kernel diffs them against what's shown and draws the difference. There's also a pixel variant that maps a 32-bit framebuffer instead of cells, with a flush per rectangle.

While a program owns the screen, reads from the terminal return input events: keys (press, repeat, release), mouse buttons, motion and the wheel, each with the pointer's position. Ctrl+C still works, and so does job control: press Ctrl+Z, and the text console comes back; type `fg`, and the program's last picture reappears.

It's fast. Under hardware virtualization, the request itself costs 0.3 µs, flushing one row 0.9 µs, and rewriting every cell on the screen 22 µs. The editor, the login screen and the compositor all draw this way, and none of them emits a single escape sequence.

## Pseudo terminals

A **pseudo terminal** (pty) is a terminal with no hardware behind it: a pair of connected endpoints. The *slave* side looks exactly like a terminal to the program running on it, a shell for example. The *master* side is held by another program, which plays the role of the screen and keyboard: it reads what the shell writes and draws it, and writes the user's keystrokes for the shell to read. Terminal emulators, remote shells and the compositor's windows all work this way.

This system's ptys work like Linux's for text. But they raised a question: what if a program running *inside* a pseudo terminal asks for a controlled screen?

<figure class="diagram">
<svg viewBox="0 0 760 226" role="img" aria-label="A pseudo terminal with a screen: the editor on the slave side flushes into a snapshot; the compositor on the master side maps the snapshot and draws it in a window; keys go back as events">
<defs><marker id="m8d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="20" y="40" width="180" height="80" rx="6" class="primary"/>
<text x="110" y="72" text-anchor="middle">the editor</text>
<text x="110" y="94" text-anchor="middle" class="small muted">on the slave side</text>
<rect x="290" y="30" width="180" height="100" rx="6" class="accent"/>
<text x="380" y="62" text-anchor="middle">the pty</text>
<text x="380" y="84" text-anchor="middle" class="small">snapshot: cursor</text>
<text x="380" y="102" text-anchor="middle" class="small">and cells</text>
<rect x="560" y="40" width="180" height="80" rx="6" class="primary"/>
<text x="650" y="72" text-anchor="middle">the compositor</text>
<text x="650" y="94" text-anchor="middle" class="small muted">holds the master</text>
<path d="M200,70 L286,70" class="line" marker-end="url(#m8d)"/>
<text x="243" y="62" text-anchor="middle" class="small">flush</text>
<path d="M470,70 L556,70" class="line" marker-end="url(#m8d)"/>
<text x="513" y="62" text-anchor="middle" class="small">changed</text>
<path d="M650,120 L650,170 L110,170 L110,124" class="line dashed" marker-end="url(#m8d)"/>
<text x="380" y="162" text-anchor="middle" class="small">keys, written back as input events</text>
<text x="380" y="210" text-anchor="middle" class="small muted">the editor takes a controlled screen as usual, and doesn't know it's inside a window</text>
</svg>
<figcaption>A controlled screen inside a pseudo terminal: the master reads the cells straight out of a snapshot.</figcaption>
</figure>

It gets one, sized to the pty's window. Its flushes go into a **snapshot** (header, cursor, cells) that the master side maps read-only. In *packet* mode, every read on the master returns a record: either text the slave wrote, or "the screen changed: these rows". The master writes keys back as input events. Snapshots are copied under a **sequence lock**: a counter in the header is odd while a copy is in progress, so the master can tell when it read a half-updated picture, and read it again.

This is what lets the editor run inside the compositor's windows with no special case at all.

<div class="keypoints">

In short

- The console interprets escape sequences on output, but input comes as key events, never as escape sequences.
- A controlled screen shares the cell grid between a program and the kernel; the program writes cells and flushes rows.
- In a pseudo terminal, the same screen goes into a snapshot that the master (the compositor) reads directly.

</div>

## Fonts: from outlines to pixels

For a long time the console used the BIOS's bitmap font, then **PSF** bitmap fonts at three sizes. Then I wanted my usual terminal font, psudoFont Liga Mono: a **TrueType** font with programming *ligatures* (`->` drawn as one arrow, `!=` as a slashed equals sign).

A TrueType font doesn't store pixels. It stores **outlines**: each glyph is a shape made of straight lines and curves, in abstract units, that can be drawn at any size. Turning a font into pixels takes three separate steps, and this system splits them between user space and the kernel.

### Step 1: rasterizing, in user space

**Rasterizing** turns an outline into pixels at a given size. The naive way is to color a pixel if its center is inside the shape, which gives jagged edges. **Anti-aliasing** does better: each pixel gets a *coverage*, the fraction of its area inside the shape, from 0 to 255, and edge pixels become partly transparent.

<figure class="diagram">
<svg viewBox="0 0 760 240" role="img" aria-label="Anti-aliasing: a diagonal edge crosses a grid of pixels; each pixel is shaded by the fraction of its area inside the shape">
<text x="150" y="22" text-anchor="middle" class="small muted">on or off: jagged</text>
<text x="560" y="22" text-anchor="middle" class="small muted">coverage: smooth</text>
<g>
<rect x="50" y="40" width="40" height="40" class="box"/><rect x="90" y="40" width="40" height="40" class="box"/><rect x="130" y="40" width="40" height="40" class="box"/><rect x="170" y="40" width="40" height="40" class="box"/><rect x="210" y="40" width="40" height="40" class="box"/>
<rect x="50" y="80" width="40" height="40" class="bar"/><rect x="90" y="80" width="40" height="40" class="box"/><rect x="130" y="80" width="40" height="40" class="box"/><rect x="170" y="80" width="40" height="40" class="box"/><rect x="210" y="80" width="40" height="40" class="box"/>
<rect x="50" y="120" width="40" height="40" class="bar"/><rect x="90" y="120" width="40" height="40" class="bar"/><rect x="130" y="120" width="40" height="40" class="bar"/><rect x="170" y="120" width="40" height="40" class="box"/><rect x="210" y="120" width="40" height="40" class="box"/>
<rect x="50" y="160" width="40" height="40" class="bar"/><rect x="90" y="160" width="40" height="40" class="bar"/><rect x="130" y="160" width="40" height="40" class="bar"/><rect x="170" y="160" width="40" height="40" class="bar"/><rect x="210" y="160" width="40" height="40" class="bar"/>
<line x1="50" y1="70" x2="250" y2="190" class="line accent-line"/>
</g>
<g>
<rect x="460" y="40" width="40" height="40" class="box"/>
<rect x="460" y="40" width="40" height="40" class="bar" fill-opacity="0.05"/>
<rect x="500" y="40" width="40" height="40" class="box"/>
<rect x="540" y="40" width="40" height="40" class="box"/>
<rect x="580" y="40" width="40" height="40" class="box"/>
<rect x="620" y="40" width="40" height="40" class="box"/>
<rect x="460" y="80" width="40" height="40" class="box"/>
<rect x="460" y="80" width="40" height="40" class="bar" fill-opacity="0.82"/>
<rect x="500" y="80" width="40" height="40" class="box"/>
<rect x="500" y="80" width="40" height="40" class="bar" fill-opacity="0.35"/>
<rect x="540" y="80" width="40" height="40" class="box"/>
<rect x="540" y="80" width="40" height="40" class="bar" fill-opacity="0.03"/>
<rect x="580" y="80" width="40" height="40" class="box"/>
<rect x="620" y="80" width="40" height="40" class="box"/>
<rect x="460" y="120" width="40" height="40" class="box"/>
<rect x="460" y="120" width="40" height="40" class="bar" fill-opacity="1"/>
<rect x="500" y="120" width="40" height="40" class="box"/>
<rect x="500" y="120" width="40" height="40" class="bar" fill-opacity="1"/>
<rect x="540" y="120" width="40" height="40" class="box"/>
<rect x="540" y="120" width="40" height="40" class="bar" fill-opacity="0.72"/>
<rect x="580" y="120" width="40" height="40" class="box"/>
<rect x="580" y="120" width="40" height="40" class="bar" fill-opacity="0.17"/>
<rect x="620" y="120" width="40" height="40" class="box"/>
<rect x="460" y="160" width="40" height="40" class="box"/>
<rect x="460" y="160" width="40" height="40" class="bar" fill-opacity="1"/>
<rect x="500" y="160" width="40" height="40" class="box"/>
<rect x="500" y="160" width="40" height="40" class="bar" fill-opacity="1"/>
<rect x="540" y="160" width="40" height="40" class="box"/>
<rect x="540" y="160" width="40" height="40" class="bar" fill-opacity="1"/>
<rect x="580" y="160" width="40" height="40" class="box"/>
<rect x="580" y="160" width="40" height="40" class="bar" fill-opacity="0.92"/>
<rect x="620" y="160" width="40" height="40" class="box"/>
<rect x="620" y="160" width="40" height="40" class="bar" fill-opacity="0.55"/>
<line x1="460" y1="70" x2="660" y2="190" class="line accent-line"/>
</g>
<text x="380" y="228" text-anchor="middle" class="small">the shape's edge (the line) cuts through pixels: coverage shades them by how much is inside</text>
</svg>
<figcaption>Anti-aliasing: an edge pixel is as dark as the share of it the shape covers.</figcaption>
</figure>

This needs floating point and a fair amount of computation, and the kernel has no floating point at all (it never touches the vector registers, part 4). So rasterizing happens in user space: a graphics library, `gfx`, reads TrueType outlines and renders them with an area-coverage rasterizer. The `font` program rasterizes every glyph at the requested size, and hands the kernel the results: 8-bit coverage boxes, a map from characters to glyphs, and the font's ligature tables.

### Step 2: shaping, in the kernel

**Shaping** decides *which* glyphs to draw for a run of text. Most of the time, one character is one glyph. But a font's **GSUB** table ("glyph substitution") can say "the glyphs for `-` followed by `>` become this arrow glyph", with rules that depend on the surrounding characters.

<figure class="diagram">
<svg viewBox="0 0 760 180" role="img" aria-label="Shaping a ligature: the characters minus and greater-than in two cells are substituted by one arrow glyph spanning both cells">
<defs><marker id="m8e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<text x="130" y="22" text-anchor="middle" class="small muted">two cells, two characters</text>
<rect x="70" y="36" width="60" height="80" rx="3" class="box"/><text x="100" y="90" text-anchor="middle" class="mono" style="font-size:34px">-</text>
<rect x="130" y="36" width="60" height="80" rx="3" class="box"/><text x="160" y="90" text-anchor="middle" class="mono" style="font-size:34px">&gt;</text>
<path d="M220,76 L316,76" class="line" marker-end="url(#m8e)"/>
<text x="268" y="66" text-anchor="middle" class="small">GSUB</text>
<text x="400" y="22" text-anchor="middle" class="small muted">one glyph over two cells</text>
<rect x="340" y="36" width="60" height="80" rx="3" class="box"/>
<rect x="400" y="36" width="60" height="80" rx="3" class="box"/>
<line x1="356" y1="76" x2="440" y2="76" class="line accent-line" style="stroke-width:4"/>
<path d="M424,62 L444,76 L424,90" class="line accent-line" style="stroke-width:4"/>
<text x="500" y="66" class="small">each cell blends the part of</text>
<text x="500" y="86" class="small">the glyph that lies over it,</text>
<text x="500" y="106" class="small">in its own colors</text>
<text x="380" y="160" text-anchor="middle" class="small muted">under the cursor, the ligature breaks back into two glyphs, so you can see which character you're on</text>
</svg>
<figcaption>A ligature: two characters, one glyph, still two cells.</figcaption>
</figure>

Shaping happens in the kernel, each time a row changes, because it's the kernel that knows what's on the console. The shaper is a header-only, integer-only GSUB engine that *both* the kernel and the user-space `gfx` library compile, so the console and the compositor's terminals shape text identically. To stay fast, each substitution rule keeps a bitmap of the glyphs that can start it, so a row costs about one bit test per glyph per rule.

### Step 3: blending, in the kernel

Finally, **blending** puts the coverage onto the screen: each pixel's color is a mix of the cell's foreground and background, weighted by coverage. Since a ligature's glyph spans several cells, each cell blends every glyph reaching over it, each in its own cell's colors.

The shaper's output was checked against HarfBuzz, the reference shaping library, on the host: 44,604 strings per font, 0 differences. A few details took care: a ligature breaks under the cursor (otherwise you can't see which character of `!=` you're on); runs are only shaped across cells of the same colors and style, so syntax highlighting splits ligatures correctly; and characters missing from the font fall back to drawn shapes (braille, so the build tool's spinner works, triangles, check marks) and then to the bitmap font.

![Ligatures in a compositor terminal](images/os/comp-fonts.png)

<div class="keypoints">

In short

- TrueType glyphs are outlines; rasterizing turns them into coverage values, done in user space because it needs floating point.
- Shaping picks glyphs, including ligatures, with the font's GSUB rules; the kernel and user space share one integer-only engine.
- Blending mixes each cell's colors by coverage, cell by cell.

</div>

## The compositor

So far, one program owns the screen at a time. A desktop with windows needs a program that owns the screen on behalf of *all* the others: a **compositor**. Each application draws its own window into its own buffer; the compositor decides where windows go, and *composes* the final picture from all those buffers, adding borders, shadows and animations.

<figure class="diagram">
<svg viewBox="0 0 760 270" role="img" aria-label="Compositor: clients draw into their own buffers; the compositor composes them with decorations into the screen's pixel memory and flushes damaged rectangles">
<defs><marker id="m8f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="20" y="20" width="170" height="54" rx="6" class="primary"/><text x="105" y="42" text-anchor="middle" class="small">shell, on a pty</text><text x="105" y="62" text-anchor="middle" class="small muted">"wrapped" client</text>
<rect x="20" y="94" width="170" height="54" rx="6" class="primary"/><text x="105" y="116" text-anchor="middle" class="small">editor, on a pty</text><text x="105" y="136" text-anchor="middle" class="small muted">"wrapped" client</text>
<rect x="20" y="168" width="170" height="54" rx="6" class="primary"/><text x="105" y="190" text-anchor="middle" class="small">paint program</text><text x="105" y="210" text-anchor="middle" class="small muted">"native": own buffer</text>
<path d="M190,47 L296,110" class="line" marker-end="url(#m8f)"/>
<path d="M190,121 L296,121" class="line" marker-end="url(#m8f)"/>
<path d="M190,195 L296,132" class="line" marker-end="url(#m8f)"/>
<rect x="300" y="60" width="200" height="120" rx="8" class="accent"/>
<text x="400" y="92" text-anchor="middle">comp</text>
<text x="400" y="114" text-anchor="middle" class="small">layout, decorations,</text>
<text x="400" y="132" text-anchor="middle" class="small">shadows, animations,</text>
<text x="400" y="150" text-anchor="middle" class="small">damage tracking</text>
<path d="M500,120 L566,120" class="line" marker-end="url(#m8f)"/>
<rect x="570" y="60" width="170" height="120" rx="8" class="box"/>
<text x="655" y="108" text-anchor="middle">the screen</text>
<text x="655" y="130" text-anchor="middle" class="small muted">a pixel controlled</text>
<text x="655" y="148" text-anchor="middle" class="small muted">screen</text>
<text x="380" y="252" text-anchor="middle" class="small muted">wrapped clients are ordinary terminal programs; native ones send their pixels over a channel</text>
</svg>
<figcaption>The compositor sits between every window and the screen.</figcaption>
</figure>

This system's compositor, `comp`, is a user program. It takes the console's pixel screen (the pixel variant of the controlled screen) and draws everything else itself. Here's what it does:

- **Tiling.** Instead of overlapping freely, windows are arranged automatically to fill the screen without overlap. There's a grid of virtual desktops (3x2 by default), each with its own layout. Windows can also float above the tiles, be pinned to every desktop, or go fullscreen, and rules match windows by program and title.
- **Two kinds of client.** *Wrapped* clients are ordinary programs on a pseudo terminal: the shell, the editor, anything. `comp` runs a terminal emulator for them and draws their cells, or reads their controlled screen's snapshot directly. *Native* clients speak the compositor's own protocol and send their own pixels.
- **Looks**: rounded corners, borders, soft shadows, transparency, and eased animations for opening, closing, moving and sliding between desktops.
- **A bar** with a mini-map of the desktops, the layout, the focused window's title and a clock; title bars with a close button; dragging to move and resize.
- **An overview** of all desktops, and a **runner**, a fuzzy launcher for programs and actions.

### Layouts

A tiling layout is a rule that turns "these N windows" into N rectangles. Three of them, sketched:

<figure class="diagram">
<svg viewBox="0 0 760 220" role="img" aria-label="Three tiling layouts: master-stack, dwindle and monocle">
<text x="125" y="22" text-anchor="middle" class="title">master-stack</text>
<rect x="20" y="36" width="210" height="140" rx="6" class="empty"/>
<rect x="26" y="42" width="112" height="128" rx="5" class="accent"/><text x="82" y="110" text-anchor="middle" class="small">1</text>
<rect x="144" y="42" width="80" height="40" rx="5" class="primary"/><text x="184" y="66" text-anchor="middle" class="small">2</text>
<rect x="144" y="86" width="80" height="40" rx="5" class="primary"/><text x="184" y="110" text-anchor="middle" class="small">3</text>
<rect x="144" y="130" width="80" height="40" rx="5" class="primary"/><text x="184" y="154" text-anchor="middle" class="small">4</text>
<text x="125" y="200" text-anchor="middle" class="small muted">one big window, the rest stacked</text>
<text x="380" y="22" text-anchor="middle" class="title">dwindle</text>
<rect x="275" y="36" width="210" height="140" rx="6" class="empty"/>
<rect x="281" y="42" width="98" height="128" rx="5" class="accent"/><text x="330" y="110" text-anchor="middle" class="small">1</text>
<rect x="385" y="42" width="94" height="62" rx="5" class="primary"/><text x="432" y="77" text-anchor="middle" class="small">2</text>
<rect x="385" y="110" width="44" height="60" rx="5" class="primary"/><text x="407" y="144" text-anchor="middle" class="small">3</text>
<rect x="435" y="110" width="44" height="60" rx="5" class="primary"/><text x="457" y="144" text-anchor="middle" class="small">4</text>
<text x="380" y="200" text-anchor="middle" class="small muted">each window halves the remaining space</text>
<text x="635" y="22" text-anchor="middle" class="title">monocle</text>
<rect x="530" y="36" width="210" height="140" rx="6" class="empty"/>
<rect x="536" y="42" width="198" height="128" rx="5" class="accent"/><text x="635" y="110" text-anchor="middle" class="small">1 (others behind)</text>
<text x="635" y="200" text-anchor="middle" class="small muted">one window at a time, full size</text>
</svg>
<figcaption>Three of the layouts a desktop can use, besides floating windows.</figcaption>
</figure>

![Two tiled shells](images/os/comp-tiled.png)

![The overview of the desktop grid](images/os/comp-overview.png)

![The runner](images/os/comp-runner.png)

### Drawing only what changed, again

Like the console, the compositor avoids redrawing the whole screen. Every change (a window's content, a moving window, the clock) marks a **damage** rectangle: "this area needs repainting". Up to 32 rectangles are kept, merged when that's cheaper. Each frame repaints just those rectangles, in full (background, windows, floating windows, bar), then flushes each one to the screen.

And it doesn't draw faster than the screen can show. The kernel counts every drawing that actually reaches the display (on virtio-gpu, when the device acknowledges the update) and exposes that count as a descriptor that becomes readable at each new **present**. The compositor waits on it before starting the next frame. That's **vsync** (synchronizing with the display) without any vsync hardware, and it means the compositor never draws frames nobody will see.

### The native protocol

Native clients connect through the kernel's **channels** (part 5). The compositor registers a service at `/run/comp-UID`, and puts its path in its children's environment. A client draws its window into shared memory (a `memfd`, a memory buffer that exists as a file descriptor), and sends that descriptor inside a channel message. The compositor maps it read-only and composes straight from it, without copying. When a new picture arrives, the previous buffer is released immediately, since the kernel has already copied it at the flush. The client gets a *frame* event after the present that showed its picture (time to draw the next one), and a *configure* event when its size, state or focus changes.

The paint program in part 1's screenshot is a native client, and so is the runner.

### Configured in funcbuild

The compositor's configuration is a funcbuild script (part 10), run by an interpreter embedded in `comp`:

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

The types (`Desktop`, `Bind`, `Rule`) are declared in `comp.fb`, so a typo in a setting is a type error with a line and column, reported before anything changes on screen. Reloading the configuration keeps the old one if the new one fails.

### Testing a compositor

A small control tool, `compctl`, talks to the compositor over a second channel. It can list windows with their exact rectangles, trigger any action, reload, or quit. That's what makes the compositor testable from a script: open windows, send keys, and check that the rectangles are exactly what a master-stack layout should produce, to the pixel. The test scripts click and drag with the virtual tablet, and animations are turned off in tests so that every frame is deterministic. The screenshots in this part come from those runs.

<div class="keypoints">

In short

- A compositor owns the screen on behalf of all windows and composes them into one picture.
- Tiling layouts turn a list of windows into rectangles automatically.
- Damage rectangles limit drawing to what changed; presents pace the frames to the display.
- Native clients share their pixels through memory descriptors sent over channels.

</div>

## What's left

virtio-gpu is used in 2D only, with one display. There's no USB, so the pointer is a virtual tablet. The fonts have no hinting (the adjustments that make small text crisp), no italic, no positioning of accents, and no fallback by font family. The compositor has no clipboard between windows, no notifications and no lock screen, and its protocol has no popups. In QEMU without hardware acceleration, a full-screen repaint costs about one frame.

Next: the programs that turn a kernel into a system: the service manager, logging in, the shell, the editor, and a C++ compiler running inside the OS.
