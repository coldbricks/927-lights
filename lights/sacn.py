"""DMX over the network: sACN, ANSI E1.31. The same 512 channels a DMX cable carries, in one UDP packet, 44 times a second.

Lighting desks and lighting software speak it, and so do the little boxes with DMX sockets and WLED controllers. A block of 512 channels is called a universe, and every universe has a multicast address of its own,
so nobody has to know anybody's address. The layout and the timing in here follow ETC's open source library (github.com/ETCLabs/sACN), and the packets were compared with those of a second implementation.
"""
import socket
import struct
import uuid

PORT, SLOTS, HEADER = 5568, 512, 126
RATE = 44                                                   # a full DMX universe takes 23 ms on the wire, so nobody can use more than this
AGAIN, KEEP = 4, .8                                         # a picture that stands still: sent four times, and after that once every 0.8 s
LOST = 2.5                                                  # seconds without a word until a source counts as gone
DISCOVERY, TELL = 64214, 10.0                               # the universe where sources say which universes they send, and how often
ACN = b"\x00\x10\x00\x00ASC-E1.17\x00\x00\x00"
ME = uuid.uuid5(uuid.NAMESPACE_DNS, f"927-lights.{socket.gethostname()}").bytes          # who is talking: always the same for the same PC


def group(universe):
    return f"239.255.{universe >> 8}.{universe & 255}"


def _part(at, end, vector, wide=True):
    """Every layer starts the same way: how much is left, and what it is."""
    return struct.pack(">HI" if wide else ">HB", 0x7000 | (end - at), vector)


def pack(universe, data, sequence, over=False, name="927 Lights", priority=100, cid=ME):
    """One packet. over: the last ones, so a receiver knows at once that nothing more comes."""
    end = HEADER + len(data)
    return b"".join((ACN, _part(16, end, 4), cid, _part(38, end, 2), name.encode()[:63].ljust(64, b"\0"), struct.pack(">BHBBH", priority, 0, sequence & 255, 0x40 if over else 0, universe),
                     _part(115, end, 2, wide=False), struct.pack(">BHHH", 0xA1, 0, 1, len(data) + 1), b"\0", bytes(data)))


def unpack(b):
    """dict(universe, data, sequence, name, cid, priority, over), or None for anything that is not light."""
    if len(b) < HEADER or b[:16] != ACN or b[18:22] != b"\0\0\0\4" or b[40:44] != b"\0\0\0\2" or b[117:123] != b"\x02\xa1\0\0\0\1" or b[125]:
        return None
    priority, _, sequence, options, universe = struct.unpack(">BHBBH", b[108:115])
    slots = struct.unpack(">H", b[123:125])[0] - 1
    if not 0 <= slots <= SLOTS or len(b) < HEADER + slots or options & 0x80 or not 1 <= universe < 64000:          # 0x80: only a preview, not for real lights
        return None
    return dict(universe=universe, data=b[HEADER:HEADER + slots], sequence=sequence, name=b[44:108].split(b"\0")[0].decode("utf8", "replace"), cid=b[22:38], priority=priority, over=bool(options & 0x40))


def discovery(universes, name="927 Lights", cid=ME):
    """Which universes we send, for desks and tools that show a list of sources."""
    end = 120 + 2 * len(universes)
    return b"".join((ACN, _part(16, end, 8), cid, _part(38, end, 2), name.encode()[:63].ljust(64, b"\0"), bytes(4), _part(112, end, 1), bytes(2), struct.pack(f">{len(universes)}H", *sorted(universes))))


def late(new, old):
    """Is this packet older than the one before? Packets can overtake each other. A big jump means the source started again."""
    return -20 < (new - old + 128) % 256 - 128 <= 0
