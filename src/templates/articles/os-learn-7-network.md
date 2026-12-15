# How a message crosses a network

*Part 7 of **Building an operating system, explained**, a series on writing an x86-64 operating system from scratch in C++.*

When your browser loads a page, it opens a connection to a server, sends a request, and reads the answer, as if it were reading and writing a file. Underneath, that "file" is a long chain of cooperating protocols: the request is cut into pieces, each piece is wrapped in several envelopes, sent as electrical signals or radio waves, possibly lost, possibly duplicated, possibly delivered out of order, and put back together on the other side.

The code that does all of this inside a kernel is called the **network stack**. It's the part most hobby kernels borrow (there's a well-known small library, lwIP, made for exactly that). This one is written from scratch, from the Ethernet frame up. This part first explains how a message crosses a network, layer by layer, and then how this kernel implements it, with one decision that keeps it manageable: **the whole stack runs in a single kernel thread**.

## Layers and envelopes

Networking is organized in **layers**, each solving one problem and relying on the layer below:

| Layer | Problem it solves | Addresses look like | Here |
|---|---|---|---|
| **Link** | get a frame to another machine on the *same* network | MAC: `52:54:00:12:34:56` | Ethernet, ARP |
| **Network** | get a packet to *any* machine, across networks | IP: `10.0.2.15` | IPv4, ICMP |
| **Transport** | get data to the right *program*, reliably if needed | port: `8888` | UDP, TCP |
| **Application** | whatever the programs want to say | | HTTP, DHCP... |

When a program sends data, each layer adds its own header in front of what the layer above gave it, like putting a letter in an envelope, then that envelope in a bigger one. The receiver opens the envelopes in the reverse order. That's **encapsulation**:

<figure class="diagram">
<svg viewBox="0 0 760 250" role="img" aria-label="Encapsulation: application data inside a TCP segment inside an IP packet inside an Ethernet frame">
<text x="20" y="30" class="small">the program's data</text>
<rect x="470" y="14" width="270" height="26" rx="3" class="box"/><text x="605" y="32" text-anchor="middle" class="small">GET / HTTP/1.1 ...</text>
<text x="20" y="80" class="small">+ TCP: ports, sequence numbers</text>
<rect x="380" y="64" width="90" height="26" rx="3" class="accent"/><text x="425" y="82" text-anchor="middle" class="small">TCP 20 B</text>
<rect x="470" y="64" width="270" height="26" rx="3" class="box"/><text x="605" y="82" text-anchor="middle" class="small muted">data</text>
<text x="20" y="130" class="small">+ IP: source and destination address</text>
<rect x="290" y="114" width="90" height="26" rx="3" class="primary"/><text x="335" y="132" text-anchor="middle" class="small">IP 20 B</text>
<rect x="380" y="114" width="90" height="26" rx="3" class="accent"/><text x="425" y="132" text-anchor="middle" class="small">TCP</text>
<rect x="470" y="114" width="270" height="26" rx="3" class="box"/><text x="605" y="132" text-anchor="middle" class="small muted">data</text>
<text x="20" y="180" class="small">+ Ethernet: MAC addresses</text>
<rect x="200" y="164" width="90" height="26" rx="3" class="primary"/><text x="245" y="182" text-anchor="middle" class="small">Eth 14 B</text>
<rect x="290" y="164" width="90" height="26" rx="3" class="primary"/><text x="335" y="182" text-anchor="middle" class="small">IP</text>
<rect x="380" y="164" width="90" height="26" rx="3" class="accent"/><text x="425" y="182" text-anchor="middle" class="small">TCP</text>
<rect x="470" y="164" width="270" height="26" rx="3" class="box"/><text x="605" y="182" text-anchor="middle" class="small muted">data</text>
<text x="20" y="230" class="small muted">a whole Ethernet frame carries at most 1500 bytes after its own header: that's the MTU</text>
</svg>
<figcaption>Each layer wraps the one above in its own header. On the wire, it's one frame.</figcaption>
</figure>

Each layer only reads its own header, and hands the rest upwards. The Ethernet code doesn't know what TCP is, and TCP doesn't care whether the frame travelled over a cable or Wi-Fi.

## The link layer: Ethernet and ARP

On a local network, machines exchange **frames**. Each network card has a **MAC address**, six bytes assigned to it, and an Ethernet frame starts with the destination's MAC, the source's MAC, and a two-byte *type* saying what's inside (IPv4, ARP...).

But programs use IP addresses, not MAC addresses. To send a packet to `10.0.2.2` on the local network, the kernel first needs that machine's MAC. It finds out with **ARP** (Address Resolution Protocol): it shouts a question to everyone on the network (a *broadcast*), and the owner answers.

<figure class="diagram">
<svg viewBox="0 0 760 200" role="img" aria-label="ARP: the guest broadcasts who has 10.0.2.2; the gateway replies with its MAC address; the waiting frame is sent">
<defs><marker id="m7a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="20" y="20" width="180" height="40" rx="6" class="primary"/><text x="110" y="45" text-anchor="middle" class="small">this OS, 10.0.2.15</text>
<rect x="560" y="20" width="180" height="40" rx="6" class="box"/><text x="650" y="45" text-anchor="middle" class="small">gateway, 10.0.2.2</text>
<line x1="110" y1="60" x2="110" y2="190" class="grid"/>
<line x1="650" y1="60" x2="650" y2="190" class="grid"/>
<path d="M110,90 L646,90" class="line" marker-end="url(#m7a)"/>
<text x="380" y="82" text-anchor="middle" class="small">to everyone: "who has 10.0.2.2? tell 10.0.2.15"</text>
<path d="M650,130 L114,130" class="line" marker-end="url(#m7a)"/>
<text x="380" y="122" text-anchor="middle" class="small">"10.0.2.2 is at 52:55:0a:00:02:02"</text>
<path d="M110,170 L646,170" class="line accent-line" marker-end="url(#m7a)"/>
<text x="380" y="162" text-anchor="middle" class="small">the frame that was waiting, now with a destination MAC</text>
</svg>
<figcaption>ARP turns an IP address into a MAC address. The answer is cached, so the question is only asked once in a while.</figcaption>
</figure>

The kernel keeps answers in an **ARP cache**. If a program sends to an address that isn't in the cache yet, the frame is held (one per unresolved address), a request goes out, and the frame leaves when the answer arrives. Requests are retried if nobody answers.

## The network layer: IP and routing

**IP** (Internet Protocol) gets a packet from any machine to any other, across many networks. Its header carries the source and destination IP addresses. IP makes no promises: a packet can be lost, duplicated or arrive out of order, and IP doesn't care.

When the kernel sends an IP packet, it makes one decision, **routing**: is the destination on my local network, or not? An IP address and a **netmask** say which addresses are local: with `10.0.2.15` and the mask `255.255.255.0`, everything from `10.0.2.0` to `10.0.2.255` is local. A local destination gets the frame directly (its MAC, via ARP). Anything else goes to the **gateway** (the router), whose job is to forward it further.

<figure class="diagram">
<svg viewBox="0 0 760 210" role="img" aria-label="Routing: a local destination is sent directly; any other destination is sent to the gateway, which forwards it">
<defs><marker id="m7b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="20" y="80" width="170" height="50" rx="6" class="primary"/><text x="105" y="102" text-anchor="middle" class="small">packet for</text><text x="105" y="120" text-anchor="middle" class="small">some address</text>
<path d="M190,105 L246,105" class="line" marker-end="url(#m7b)"/>
<rect x="250" y="70" width="190" height="70" rx="6" class="accent"/><text x="345" y="98" text-anchor="middle" class="small">in 10.0.2.0/24?</text><text x="345" y="118" text-anchor="middle" class="small muted">(address AND mask)</text>
<path d="M440,90 L536,40" class="line" marker-end="url(#m7b)"/>
<path d="M440,120 L536,170" class="line" marker-end="url(#m7b)"/>
<text x="470" y="56" class="small">yes</text>
<text x="470" y="164" class="small">no</text>
<rect x="540" y="14" width="200" height="50" rx="6" class="box"/><text x="640" y="36" text-anchor="middle" class="small">send straight to it</text><text x="640" y="54" text-anchor="middle" class="small muted">ARP for its MAC</text>
<rect x="540" y="146" width="200" height="50" rx="6" class="box"/><text x="640" y="168" text-anchor="middle" class="small">send to the gateway</text><text x="640" y="186" text-anchor="middle" class="small muted">ARP for the gateway's MAC</text>
</svg>
<figcaption>The one routing decision of a simple host: local, or through the gateway.</figcaption>
</figure>

This kernel's IPv4 does exactly that. It doesn't **fragment**: a packet too big for one frame would have to be cut into fragments and reassembled, which it doesn't do. Received fragments are dropped, and nothing bigger than the MTU (1500 bytes) is sent.

**ICMP** is IP's companion for control messages. Its best-known use is `ping`: an *echo request*, answered by an *echo reply*. The kernel answers pings (so the host can ping the guest), sends them for the kernel shell's `ping` command, and answers UDP sent to a closed port with "port unreachable".

### Getting an address: DHCP

How does the machine know it's `10.0.2.15`, with gateway `10.0.2.2`? It asks, with **DHCP** (Dynamic Host Configuration Protocol). At boot, before it has any address, the kernel broadcasts a *discover*; a DHCP server *offers* an address; the kernel *requests* it; the server *acknowledges*. The answer also gives the netmask, the gateway, a DNS server, and a **lease**: how long the address is valid. The kernel renews it when half the lease has passed.

<figure class="diagram">
<svg viewBox="0 0 760 230" role="img" aria-label="DHCP exchange: discover, offer, request, acknowledge">
<defs><marker id="m7c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="20" y="16" width="180" height="40" rx="6" class="primary"/><text x="110" y="41" text-anchor="middle" class="small">this OS, no address yet</text>
<rect x="560" y="16" width="180" height="40" rx="6" class="box"/><text x="650" y="41" text-anchor="middle" class="small">DHCP server</text>
<line x1="110" y1="56" x2="110" y2="220" class="grid"/>
<line x1="650" y1="56" x2="650" y2="220" class="grid"/>
<path d="M110,84 L646,84" class="line" marker-end="url(#m7c)"/><text x="380" y="76" text-anchor="middle" class="small">discover: "anyone giving out addresses?"</text>
<path d="M650,122 L114,122" class="line" marker-end="url(#m7c)"/><text x="380" y="114" text-anchor="middle" class="small">offer: "you can have 10.0.2.15"</text>
<path d="M110,160 L646,160" class="line" marker-end="url(#m7c)"/><text x="380" y="152" text-anchor="middle" class="small">request: "I'll take 10.0.2.15"</text>
<path d="M650,198 L114,198" class="line" marker-end="url(#m7c)"/><text x="380" y="190" text-anchor="middle" class="small">ack: "it's yours: mask, gateway 10.0.2.2, DNS, lease"</text>
</svg>
<figcaption>DHCP in four messages. You can see its result in the boot log shown in part 1.</figcaption>
</figure>

## The transport layer: UDP and TCP

IP delivers packets to a *machine*. The transport layer delivers data to a *program* on that machine, identified by a **port** number: a web server listens on port 80 or, here, 8888. There are two transport protocols, with very different promises.

### UDP: postcards

**UDP** (User Datagram Protocol) adds almost nothing to IP: source and destination ports, a length, a checksum. Each message, a *datagram*, travels alone. It may be lost, duplicated or reordered, and UDP won't tell you. It's simple and fast, and good for things like DHCP or DNS, where a lost question is simply asked again.

This kernel's UDP sends datagrams of up to 1472 bytes (what fits in one frame after the IP and UDP headers), and queues up to 64 KiB of received datagrams per socket.

### TCP: a reliable stream out of unreliable packets

**TCP** (Transmission Control Protocol) is where the real work is. On top of IP, which can lose and reorder packets, it gives programs a **reliable, ordered stream of bytes**: what one side writes, the other reads, all of it, in order, or the connection reports an error. Three ideas make that possible.

**1. Connections, opened with a handshake.** Before any data, the two sides agree to talk, and each picks a starting number for its bytes:

<figure class="diagram">
<svg viewBox="0 0 760 362" role="img" aria-label="TCP connection: three-way handshake SYN, SYN-ACK, ACK; data and acknowledgement; closing with FIN and ACK in each direction">
<defs><marker id="m7d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker><marker id="m7e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head accent-head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="20" y="10" width="160" height="36" rx="6" class="primary"/><text x="100" y="33" text-anchor="middle" class="small">client</text>
<rect x="580" y="10" width="160" height="36" rx="6" class="box"/><text x="660" y="33" text-anchor="middle" class="small">server (listening)</text>
<line x1="100" y1="46" x2="100" y2="334" class="grid"/>
<line x1="660" y1="46" x2="660" y2="334" class="grid"/>
<path d="M100,78 L656,92" class="line" marker-end="url(#m7d)"/><text x="380" y="72" text-anchor="middle" class="small">SYN, seq = 1000</text>
<path d="M660,122 L104,136" class="line" marker-end="url(#m7d)"/><text x="380" y="116" text-anchor="middle" class="small">SYN + ACK, seq = 5000, ack = 1001</text>
<path d="M100,166 L656,180" class="line" marker-end="url(#m7d)"/><text x="380" y="160" text-anchor="middle" class="small">ACK, ack = 5001: connected</text>
<path d="M100,216 L656,230" class="line accent-line" marker-end="url(#m7e)"/><text x="380" y="210" text-anchor="middle" class="small">data: bytes 1001 to 1100</text>
<path d="M660,260 L104,274" class="line" marker-end="url(#m7d)"/><text x="380" y="254" text-anchor="middle" class="small">ACK, ack = 1101: "got everything before 1101"</text>
<path d="M100,304 L656,318" class="line dashed" marker-end="url(#m7d)"/><text x="380" y="298" text-anchor="middle" class="small">FIN: "I'm done sending" (and the same from the other side)</text>
<text x="20" y="352" class="small muted">time flows downwards</text>
</svg>
<figcaption>A TCP connection's life: the handshake, data with acknowledgements, and the close.</figcaption>
</figure>

**2. Sequence numbers and acknowledgements.** Every byte has a number. Each segment says which bytes it carries, and the receiver answers with an **ACK**: "I have everything before byte N". If the sender doesn't get an ACK in time, it assumes the segment was lost and **retransmits** it. Duplicates are recognized by their numbers and dropped, and out-of-order segments can be put back in place.

How long is "in time"? Too short, and you resend segments that weren't lost; too long, and a lost segment stalls the connection. TCP measures the round-trip time as it goes and computes the timeout from it, with a standard formula (RFC 6298, which this kernel follows).

**3. Windows.** A fast sender shouldn't drown a slow receiver. Each ACK also carries a **window**: how many more bytes the receiver has room for. The sender never has more unacknowledged bytes in flight than the window allows.

<figure class="diagram">
<svg viewBox="0 0 760 170" role="img" aria-label="Sliding window: acknowledged bytes, bytes in flight, bytes allowed by the window, bytes not yet allowed">
<rect x="20" y="40" width="180" height="40" rx="3" class="box"/><text x="110" y="65" text-anchor="middle" class="small">acknowledged</text>
<rect x="200" y="40" width="200" height="40" rx="3" class="accent"/><text x="300" y="65" text-anchor="middle" class="small">sent, waiting for ACK</text>
<rect x="400" y="40" width="160" height="40" rx="3" class="primary"/><text x="480" y="65" text-anchor="middle" class="small">may send now</text>
<rect x="560" y="40" width="180" height="40" rx="3" class="empty"/><text x="650" y="65" text-anchor="middle" class="small muted">must wait</text>
<line x1="200" y1="96" x2="560" y2="96" class="line"/>
<line x1="200" y1="90" x2="200" y2="102" class="line"/>
<line x1="560" y1="90" x2="560" y2="102" class="line"/>
<text x="380" y="122" text-anchor="middle" class="small">the window: as many bytes as the receiver said it has room for</text>
<text x="380" y="150" text-anchor="middle" class="small muted">each ACK moves the window to the right: the stream "slides" through it</text>
</svg>
<figcaption>The sliding window, seen from the sender.</figcaption>
</figure>

Closing is a handshake too: each side sends a **FIN** ("I'm done sending") and the other acknowledges it. Afterwards, the side that closed first waits in a state called `TIME_WAIT`, so that a stray late segment from this connection can't be mistaken for part of a new one.

All of this is described as a **state machine**: a connection is always in one of eleven states (`LISTEN`, `SYN_SENT`, `ESTABLISHED`, `FIN_WAIT_1`, `TIME_WAIT`...), and each received segment or user action moves it to another. The original specification, RFC 793, gives the full table.

### What this TCP has, and what it doesn't

This kernel's TCP implements:

- RFC 793's full state machine, all eleven states;
- the MSS option (each side says the largest segment it accepts);
- a 32 KiB buffer, a *ring*, in each direction, which is also the window it advertises;
- retransmission with RFC 6298's timeout ("go-back-N": after a timeout, resend from the first unacknowledged byte);
- **zero-window probes**: if the receiver's window drops to 0, the sender asks again from time to time, so the connection can't deadlock if the "window open again" message is lost;
- **resets** (`RST`, "this connection doesn't exist or is aborted") where Linux sends them, such as closing with unread data;
- `TIME_WAIT` of 2 seconds, and half-closed connections nobody owns anymore dropped after 60.

And what it doesn't have: **congestion control** (slowing down when the *network*, not the receiver, is overloaded), SACK (telling the sender exactly which pieces arrived), timestamps, an out-of-order queue (an out-of-order segment is dropped and answered with a duplicate ACK, which makes the sender resend), delayed ACKs (every segment is acknowledged at once), and Nagle's algorithm (grouping small writes).

That list would matter a lot on the open internet. On a virtual network where nothing is lost or reordered, it moves data just fine, and each missing piece is a separate, well-known algorithm that can be added without restructuring anything.

<div class="keypoints">

In short

- Each layer adds a header: Ethernet (MAC addresses), IP (IP addresses), TCP or UDP (ports).
- ARP finds the MAC address for an IP; routing decides between a local destination and the gateway; DHCP gives the machine its address.
- UDP sends independent datagrams; TCP builds a reliable ordered stream with sequence numbers, acknowledgements, retransmissions and windows.

</div>

## One thread for the whole stack

Now to how this kernel organizes it. There's one real network driver, **virtio-net** (QEMU's virtual network card), and one fake device, **loopback** (`lo`, address `127.0.0.1`), for a machine talking to itself. A device is just a name, a MAC address, and a function that transmits one whole Ethernet frame. Loopback's transmit function hands the frame straight back to the receive path, so `127.0.0.1` goes through exactly the same code as the real network.

Received frames all take one path:

<figure class="diagram">
<svg viewBox="0 0 760 330" role="img" aria-label="Receive path: the virtio-net interrupt copies the frame to a queue and wakes the net thread, which runs Ethernet, ARP, IPv4, ICMP, UDP and TCP one frame at a time, plus timers every 10 milliseconds">
<defs><marker id="m7f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="20" y="20" width="200" height="46" rx="6" class="box"/><text x="120" y="48" text-anchor="middle" class="small">virtio-net interrupt</text>
<path d="M220,43 L266,43" class="line" marker-end="url(#m7f)"/>
<rect x="270" y="20" width="230" height="46" rx="6" class="primary"/><text x="385" y="40" text-anchor="middle" class="small">copy the frame to a queue,</text><text x="385" y="58" text-anchor="middle" class="small">wake the "net" thread</text>
<path d="M385,66 L385,96" class="line" marker-end="url(#m7f)"/>
<rect x="20" y="100" width="720" height="214" rx="10" class="accent"/>
<text x="36" y="122" class="title">the "net" kernel thread</text>
<text x="36" y="140" class="small muted">one frame at a time</text>
<rect x="40" y="160" width="110" height="40" rx="5" class="box"/><text x="95" y="185" text-anchor="middle" class="small">Ethernet</text>
<path d="M150,170 L186,164" class="line" marker-end="url(#m7f)"/>
<path d="M150,184 L186,200" class="line" marker-end="url(#m7f)"/>
<rect x="190" y="148" width="90" height="30" rx="5" class="box"/><text x="235" y="168" text-anchor="middle" class="small">ARP</text>
<rect x="190" y="184" width="90" height="36" rx="5" class="box"/><text x="235" y="207" text-anchor="middle" class="small">IPv4</text>
<path d="M280,202 L326,150" class="line" marker-end="url(#m7f)"/>
<path d="M280,202 L326,202" class="line" marker-end="url(#m7f)"/>
<path d="M280,202 L326,254" class="line" marker-end="url(#m7f)"/>
<rect x="330" y="132" width="90" height="36" rx="5" class="box"/><text x="375" y="155" text-anchor="middle" class="small">ICMP</text>
<rect x="330" y="184" width="90" height="36" rx="5" class="box"/><text x="375" y="207" text-anchor="middle" class="small">UDP</text>
<rect x="330" y="236" width="90" height="36" rx="5" class="box"/><text x="375" y="259" text-anchor="middle" class="small">TCP</text>
<path d="M420,202 L466,202" class="line" marker-end="url(#m7f)"/>
<path d="M420,254 L466,254" class="line" marker-end="url(#m7f)"/>
<rect x="470" y="184" width="250" height="36" rx="5" class="primary"/><text x="595" y="207" text-anchor="middle" class="small">socket queues</text>
<rect x="470" y="236" width="250" height="36" rx="5" class="primary"/><text x="595" y="259" text-anchor="middle" class="small">connection state, socket rings</text>
<text x="470" y="142" class="small">and every 10 ms: timers</text>
<text x="470" y="162" class="small muted">ARP retries, DHCP, retransmits, TIME_WAIT</text>
<text x="40" y="298" class="small muted">sending runs in the sender's own thread: a write builds the frame and hands it to the device</text>
</svg>
<figcaption>Every received frame goes through one kernel thread, which owns the whole protocol state.</figcaption>
</figure>

The interrupt handler does the minimum (copy the frame, wake the thread) and returns. The network thread then processes frames one at a time, and every 10 ms runs the protocols' timers. Sending happens in the thread of whoever sends: a `write` on a TCP socket builds the frame on its own stack and gives it to the device, which copies it.

All of the stack's state, every socket included, is only touched with interrupts off. On one processor, as part 4 explained, that *is* the lock. The network thread holds it for one frame; a system call holds it for one operation on one socket. And neither touches a program's memory while holding it: a page fault with interrupts off would be a disaster, so system calls copy through kernel buffers first.

The result reads like a single-threaded program, which is what it effectively is: a received segment and a `write` on the same connection can never interleave halfway through. For a protocol as full of subtle cases as TCP, that's worth a lot.

## Sockets are files

Programs use the network through **sockets**: a socket is an endpoint of communication that a program creates, connects or binds to an address, then reads and writes.

In this kernel, a socket is an open file on a nameless node of kind "socket". That one decision gives a lot for free: `read`, `write`, `poll`, `select`, non-blocking mode, `dup`, and inheritance across `fork` all work exactly as they do on a pipe, because they're the same code paths.

The calls themselves are Linux's: `socket`, `bind`, `listen`, `accept4`, `connect`, `send` and `recv` with their variants and flags, `shutdown`, socket options. ca's networking wrappers needed no change, and neither did the test programs that also run on Linux. `/proc/network` and the kernel shell's `net` command show devices, counters, and every socket with its state.

## Local sockets: AF_UNIX

Sockets aren't only for networks. **AF_UNIX** sockets connect programs *on the same machine*, named by a path in the file tree (like `/tmp/app.sock`) instead of an address and a port. They came later, when the compositor needed them, and they're richer than network sockets: stream, datagram and "sequenced packet" types, socket pairs, abstract names that don't appear in the tree.

Their special power is what a message can carry. Besides bytes:

- **open files** (`SCM_RIGHTS`, up to 253 per message): the receiver gets its own descriptor for the same open file, pipe, socket or shared memory;
- **the sender's credentials** (its process and user ids), checked by the kernel, so the receiver can trust them.

A stream read joins messages together, but stops after one that carried files, so descriptors never end up attached to the wrong bytes.

There's one known leak: if a socket is sent through *itself* and then closed, it's never freed, because it's still "in flight" in its own queue. Linux has a dedicated garbage collector for such cycles; this kernel doesn't yet.

## Programs on top

A few small programs make the stack usable:

- `nc`: connect or listen, TCP or UDP, and pass data through, like the classic netcat.
- `netecho`: the echo service on TCP and UDP port 7 (it sends back whatever it receives).
- `shelld`: a shell over TCP port 23. You sign in with an account's password, and the session runs on a pseudo terminal (part 8). It's bare TCP, not SSH, so it's for a virtual machine on your own computer, not a real network.
- `proxy`: a small **reverse proxy**, a web server that either serves files itself or forwards each request to another server.

The proxy is configured in funcbuild (part 10), which it embeds as its configuration language:

```fbuild
# filename: /etc/proxy.fb
require([/share/proxy/proxy.fb])

engine = Engine()
engine.add("localhost", Config("/srv/hello", Addr("0.0.0.0", 8888)))
```

The configuration is type-checked before it runs (a mistake is reported with its line and column), then the proxy copies the sites out of the interpreter, frees it and starts listening. A site serves a directory, or forwards every request to another address, adding headers that tell the real server who the client was. The request's `Host` header picks the site. Each connection gets its own child process, the way classic Unix servers did it.

### Reaching the guest from the host

The virtual machine sits on QEMU's **user network**: a small private network that QEMU simulates in software, with a gateway at `10.0.2.2` and a DHCP server that gives the guest `10.0.2.15`. From the outside, nothing can reach `10.0.2.15` directly, so QEMU **forwards ports**: connections to a port on the host are passed to a port in the guest.

<figure class="diagram">
<svg viewBox="0 0 760 250" role="img" aria-label="QEMU user network: host ports 5007, 5023 and 5088 forwarded to guest ports 7, 23 and 8888">
<defs><marker id="m7g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect x="20" y="20" width="210" height="210" rx="10" class="box"/>
<text x="125" y="46" text-anchor="middle" class="title">the host (Linux)</text>
<text x="40" y="90" class="small mono">127.0.0.1:5007</text>
<text x="40" y="140" class="small mono">127.0.0.1:5023</text>
<text x="40" y="190" class="small mono">127.0.0.1:5088</text>
<rect x="280" y="20" width="200" height="210" rx="10" class="primary"/>
<text x="380" y="46" text-anchor="middle" class="title">QEMU</text>
<text x="380" y="210" text-anchor="middle" class="small">user network,</text>
<text x="380" y="224" text-anchor="middle" class="small">gateway 10.0.2.2</text>
<rect x="530" y="20" width="210" height="210" rx="10" class="accent"/>
<text x="635" y="46" text-anchor="middle" class="title">the guest, 10.0.2.15</text>
<text x="560" y="90" class="small">port 7: netecho</text>
<text x="560" y="140" class="small">port 23: shelld</text>
<text x="560" y="190" class="small">port 8888: proxy</text>
<path d="M180,86 L550,86" class="line" marker-end="url(#m7g)"/>
<path d="M180,136 L550,136" class="line" marker-end="url(#m7g)"/>
<path d="M180,186 L550,186" class="line" marker-end="url(#m7g)"/>
</svg>
<figcaption>Port forwarding: the host reaches the guest's services through local ports.</figcaption>
</figure>

So from the host, `http://127.0.0.1:5088/` reaches the proxy. The page is served by a reverse proxy, over a TCP stack, over a virtio driver, all written for this project, configured in a language also written for it.

## Testing against the real world

A network stack can't be tested alone: it needs someone to talk to. The test tool gives every virtual machine a network card with ports forwarded from the host, and test scripts can run commands *on the host* in the middle of a boot. A network test looks like this:

1. In the guest: the kernel shell's `net` and `ping`, then a socket test program over loopback.
2. From the host, through the forwarded ports: 300 KB echoed by `netecho` and compared byte for byte, 20 UDP datagrams, a `shelld` session (and a wrong password refused).
3. From the guest: `nc` sends a file to a listener on the host, which compares it with the original.

The proxy has its own test: the host fetches the hello page, a missing page (404), a path trying to escape the site's directory (400), and a site forwarded to a small web server on the host, which checks the headers it receives. The other end of every one of these exchanges is Linux's own network stack, which is about as demanding a peer as you can get.

<div class="keypoints">

In short

- The whole stack runs in one kernel thread with interrupts off as its lock, so it behaves like a single-threaded program.
- Sockets are files, so they get reading, writing, polling and inheritance for free.
- AF_UNIX sockets carry open files and verified credentials between local programs.
- Tests talk to the guest from the host through QEMU's forwarded ports.

</div>

## What's left

IPv4 only (no IPv6), no raw sockets, no multicast, no fragments. No DNS resolver: the DNS server's address arrives with DHCP and nothing uses it yet. Interfaces can't be configured by hand, and ports below 1024 aren't reserved for root. And one detail I haven't chased: `ping` on loopback takes about 10 ms, which looks more like the network thread's wake-up than like the protocols.

Next: the screen, from pixels and a text console to terminals, fonts and a compositor with windows.
