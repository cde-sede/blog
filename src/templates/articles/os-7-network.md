# A TCP/IP stack in one kernel thread

*Part 7 of a series on writing an x86-64 operating system from scratch in C++ on ca, my standard-library-free C++ library.*

Networking is the part most hobby kernels borrow (lwIP is right there). This one is written from the Ethernet frame up, and it stays manageable mostly because of one decision: **the whole stack runs in one kernel thread**, and its lock is "interrupts off".

## The shape of the stack

There's one network driver, virtio-net, and one fake device, `lo`. A device is what a driver registers: a name, a MAC address, and a transmit function that takes one whole Ethernet frame. Loopback's transmit hands the frame straight back to the receive path, so `127.0.0.1` goes through exactly the same code as the wire.

Received frames take one path:

```
  virtio-net interrupt
        │
        ▼
  receive_frame()  ── copies the frame into a queue, wakes "net"
        │
        ▼
  "net" kernel thread
        │  one frame at a time:
        ├─► Ethernet ─► ARP
        │            └► IPv4 ─► ICMP
        │                    ├► UDP ─► socket queues
        │                    └► TCP ─► connection state, socket rings
        │
        └─► every 10 ms: timers (ARP retries, DHCP, TCP retransmits, TIME_WAIT)
```

Sending runs in whoever sends. A `write` on a TCP socket builds the frame on its own kernel stack and hands it to the device, which copies it. There's no transmit queue in the stack itself.

All of the stack's state, every socket included, belongs to interrupts-off sections. With one CPU, that *is* the lock, the same as for pipes and the scheduler. The network thread holds it for one frame, a system call for one operation on one socket. Neither touches user memory while holding it: calls copy through kernel buffers first, because a page fault in an interrupts-off section would be a disaster.

This makes the code read like a single-threaded program, which is what it effectively is. A received segment and a `write` on the same connection can never interleave halfway through.

## From the wire up

**DHCP** configures each card at boot: address, netmask, router and DNS server, with renewal at half the lease. On QEMU's user network that gives `10.0.2.15`, gateway `10.0.2.2`, and you can see it in the boot log from part 1.

**ARP** keeps a cache, and one frame can wait per unresolved entry. If you send to an address whose MAC isn't known yet, that frame is held, a request goes out, and the frame leaves when the answer arrives.

**IPv4** routes to the local network or the gateway. It doesn't fragment: received fragments are dropped, and nothing bigger than the MTU is sent. **ICMP** answers echo requests (so the host can ping the guest), sends them for the kernel shell's `ping` command, and sends "port unreachable" for UDP to a closed port.

**UDP** is datagrams of up to 1472 bytes (one Ethernet frame), queued up to 64 KiB per socket.

**TCP** is where the work is. What it has:

- RFC 793's state machine, all of it: `SYN_SENT`, `SYN_RECEIVED`, `ESTABLISHED`, the two `FIN_WAIT`s, `CLOSE_WAIT`, `CLOSING`, `LAST_ACK`, `TIME_WAIT`.
- The MSS option.
- A 32 KiB ring in each direction, which is also the advertised window (no window scaling).
- Go-back-N retransmission with RFC 6298's timeout calculation.
- Zero-window probes, so a stalled receiver doesn't deadlock the connection.
- Resets where Linux sends them: closing with unread data, data arriving for a connection nobody owns anymore.
- `TIME_WAIT` of 2 seconds, and orphaned connections in `FIN_WAIT_2` dropped after 60.

And what it doesn't: no congestion control, no SACK, no timestamps, no out-of-order queue (an out-of-order segment is dropped and answered with a duplicate ACK), no delayed ACKs (every segment is acknowledged at once), and no Nagle (a partial segment is only held back while the same call is still adding to it).

That list sounds like a lot is missing, and for the open internet it would be. On a virtual network where nothing is lost or reordered, it moves data fine, and each missing piece is a separate, well-known algorithm I can add without restructuring anything.

## Sockets are files

A socket is an open file on a nameless node of kind "socket". That one decision gives a lot for free: `read`, `write`, `poll`, `select`, `O_NONBLOCK`, `FIONREAD`, `dup` and inheritance across `fork` all work exactly as on a pipe, because they're the same code paths.

The calls themselves are Linux's: `socket`, `bind`, `listen`, `accept4`, `connect` (with `EINPROGRESS` and `SO_ERROR` for the non-blocking case), `send`/`recv` and their `msg`/`from`/`to` variants with `MSG_DONTWAIT`, `MSG_PEEK`, `MSG_TRUNC`, `MSG_WAITALL` and `MSG_NOSIGNAL`, `shutdown`, socket options, `getsockname`, `getpeername`. ca's networking wrappers needed no change, and neither did the test programs that run on Linux too.

`/proc/network` and the kernel shell's `net` command list devices, counters and every socket with its state.

## AF_UNIX

Local sockets came later, when the compositor needed them, and they're richer than the network ones: stream, datagram and seqpacket types, `socketpair`, names as paths in the tree (on tmpfs or ext2), abstract names, and autobind.

The interesting part is what a message carries. Besides bytes, it can carry **open files** (`SCM_RIGHTS`, up to 253 of them) and the sender's **credentials** (`SO_PEERCRED`, `SCM_CREDENTIALS`, checked the way Linux checks them). A stream read joins messages together but stops after one that carried files, so descriptors never end up attached to the wrong bytes.

There's one known leak: no garbage collection of descriptors in flight in a cycle. A socket sent over itself and then closed is never freed. Linux has a dedicated collector for this. I don't yet.

## Programs on top

A few small programs make the stack usable:

- `nc`: connect or listen, TCP or UDP, like netcat.
- `netecho`: the echo service on TCP and UDP port 7.
- `shelld`: a shell over TCP port 23. You sign in with an account's password (only accounts that have one), and the session runs on a pseudo terminal whose master the connection relays. It's bare TCP, not telnet or SSH, so your own terminal has to be put in raw mode by hand.
- `proxy`: a small reverse proxy.

The proxy is a nice example of how the pieces fit together. It's configured with funcbuild, my build language, which the proxy embeds as its configuration language. Here's a configuration serving a directory:

```fbuild
# filename: /etc/proxy.fb
require([/share/proxy/proxy.fb])

engine = Engine()
engine.add("localhost", Config("/srv/hello", Addr("0.0.0.0", 8888)))
```

The script is type-checked before it runs (errors come with a line and column), then the proxy copies the sites out of the interpreter, frees the interpreter's memory and starts listening. A site's root is either a directory (files served with `GET` and `HEAD`, `index.html` for directories, `..` segments refused) or another address, in which case every request is forwarded with `X-Forwarded-For` and `X-Forwarded-Proto` added. The `Host` header picks the site. Each connection gets its own child process, the way classic Unix servers did it.

Under the init system, a service starts it at boot, and from the host, `http://127.0.0.1:5088/` reaches it through QEMU's port forwarding. It's served by a reverse proxy, over a TCP stack, over a virtio driver, all written for this project, configured in a language also written for it.

## Testing against the real world

The network tests need something outside the guest to talk to, so the test driver gives every QEMU boot a virtio-net card with ports forwarded from the host, and test scripts can run commands *on the host* in the middle of a boot. A network test then looks like this:

1. In the guest, the kernel shell's `net` and `ping`, then `sockettest` over loopback.
2. From the host, through the forwarded ports: 300 KB echoed by `netecho` and compared, 20 UDP datagrams, a `shelld` session (with a wrong password refused).
3. From the guest, `nc 10.0.2.2 PORT` sending a file to a listener on the host, which compares it with the build's copy.

The proxy has its own test: the host fetches the hello page, a missing page (404), a path trying to escape the root (400), and then a site forwarded to a small web server on the host, which checks that it sees the right `Host` and `X-Forwarded-For` headers.

## What's left

IPv4 only (no IPv6), no raw or ICMP sockets, no multicast, no IP options or fragments. No DNS resolver: the DNS server address comes from DHCP and nothing uses it yet. Interfaces can't be configured by hand. Ports below 1024 aren't reserved for root. And there's an unexplained detail I haven't chased: ping on loopback takes about 10 ms, which smells like the network thread's wake-up rather than the protocol.

Next time: graphics, from the BIOS font to a compositor with shadows and animations.
