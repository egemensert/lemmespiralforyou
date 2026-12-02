from hr import parse


def test_uint8_rate_no_rr():
    assert parse(bytes([0x00, 72])) == (72, [])


def test_uint16_rate():
    assert parse(bytes([0x01, 0x48, 0x00])) == (72, [])


def test_rr_intervals():
    # 0x0340 = 832/1024 s = 812.5 ms
    assert parse(bytes([0x10, 72, 0x40, 0x03])) == (72, [812.5])


def test_energy_then_two_rr():
    # flags: energy expended (bit 3) + RR (bit 4); energy is skipped
    bpm, rr = parse(bytes([0x18, 75, 0x10, 0x00, 0x40, 0x03, 0x00, 0x04]))
    assert bpm == 75 and rr == [812.5, 1000.0]
