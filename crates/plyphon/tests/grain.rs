//! Granular synthesis: `GrainSin` spawns windowed sine grains on a trigger and pans them across the
//! output channels.

use plyphon::{
    AddAction, Buffer, InputRef, Options, ROOT_GROUP_ID, Rate, SynthDef, UnitSpec, engine,
};

const SR: f32 = 48_000.0;

fn goertzel(samples: &[f32], freq: f32) -> f32 {
    let n = samples.len();
    let k = (0.5 + n as f32 * freq / SR).floor();
    let w = 2.0 * std::f32::consts::PI * k / n as f32;
    let coeff = 2.0 * w.cos();
    let (mut s1, mut s2) = (0.0f32, 0.0f32);
    for &x in samples {
        let s = x + coeff * s1 - s2;
        s2 = s1;
        s1 = s;
    }
    (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0).sqrt() / n as f32
}

fn u(i: u32) -> InputRef {
    InputRef::Unit { unit: i, output: 0 }
}

fn c(v: f32) -> InputRef {
    InputRef::Constant(v)
}

/// Render `units` (interleaved) into `channels` output channels.
fn render(units: Vec<UnitSpec>, channels: usize, frames: usize) -> Vec<f32> {
    let (mut controller, _nrt, mut world) = engine(Options {
        sample_rate: SR as f64,
        output_channels: channels,
        ..Options::default()
    });
    controller.add_synthdef(SynthDef {
        name: "g".to_string(),
        params: vec![],
        units,
    });
    controller
        .synth_new("g", ROOT_GROUP_ID, AddAction::Tail)
        .expect("synth_new");
    let mut out = vec![0.0f32; frames * channels];
    world.fill(&mut out, channels);
    out
}

/// Render `units` into `channels` output channels with a mono sine buffer installed at `bufnum`.
fn render_with_buffer(
    units: Vec<UnitSpec>,
    channels: usize,
    frames: usize,
    bufnum: usize,
    buf: Buffer,
) -> Vec<f32> {
    let (mut controller, _nrt, mut world) = engine(Options {
        sample_rate: SR as f64,
        output_channels: channels,
        ..Options::default()
    });
    controller
        .buffer_set(bufnum, Box::new(buf))
        .expect("buffer_set");
    controller.add_synthdef(SynthDef {
        name: "g".to_string(),
        params: vec![],
        units,
    });
    controller
        .synth_new("g", ROOT_GROUP_ID, AddAction::Tail)
        .expect("synth_new");
    let mut out = vec![0.0f32; frames * channels];
    world.fill(&mut out, channels);
    out
}

/// A mono buffer of `cycles` whole sine cycles over `frames` samples - seamless to loop.
fn sine_buffer(frames: usize, cycles: usize) -> Buffer {
    let samples: Vec<f32> = (0..frames)
        .map(|i| (std::f32::consts::TAU * cycles as f32 * i as f32 / frames as f32).sin())
        .collect();
    Buffer::from_interleaved(samples, 1, SR as f64)
}

fn impulse(freq: f32) -> UnitSpec {
    UnitSpec::new("Impulse", Rate::Audio, vec![c(freq), c(0.0)], 1)
}

/// `GrainSin(numChannels, Impulse(unit 0), dur, freq, pan, envbufnum=-1, maxGrains=32)`.
fn grain_sin(num_ch: usize, freq: f32, pan: f32) -> UnitSpec {
    UnitSpec::new(
        "GrainSin",
        Rate::Audio,
        vec![u(0), c(0.03), c(freq), c(pan), c(-1.0), c(32.0)],
        num_ch,
    )
}

#[test]
fn grain_sin_rings_at_the_grain_frequency() {
    // A 20 Hz impulse train triggers 440 Hz windowed sine grains.
    let out = render(
        vec![
            impulse(20.0),
            grain_sin(1, 440.0, 0.0),
            UnitSpec::new("Out", Rate::Audio, vec![c(0.0), u(1)], 0),
        ],
        1,
        SR as usize / 4,
    );
    assert!(
        out.iter().all(|s| s.is_finite()),
        "GrainSin must stay finite"
    );
    assert!(
        out.iter().all(|&s| s.abs() < 3.0),
        "windowed grains stay bounded"
    );
    let at = goertzel(&out, 440.0);
    assert!(
        at > 8.0 * goertzel(&out, 660.0),
        "grains should ring at 440 (440={at})"
    );
    // The grains actually sound (they are not all silent).
    assert!(at > 0.02, "grains should be audible (440={at})");
}

/// Per-channel energy at 440 Hz for a stereo `GrainSin` panned by `pan`.
fn stereo_energy(pan: f32) -> (f32, f32) {
    let out = render(
        vec![
            impulse(20.0),
            grain_sin(2, 440.0, pan),
            UnitSpec::new(
                "Out",
                Rate::Audio,
                vec![
                    c(0.0),
                    InputRef::Unit { unit: 1, output: 0 },
                    InputRef::Unit { unit: 1, output: 1 },
                ],
                0,
            ),
        ],
        2,
        SR as usize / 4,
    );
    let ch0: Vec<f32> = out.iter().step_by(2).copied().collect();
    let ch1: Vec<f32> = out.iter().skip(1).step_by(2).copied().collect();
    (goertzel(&ch0, 440.0), goertzel(&ch1, 440.0))
}

#[test]
fn grain_sin_pans_across_channels() {
    // pan = -1 puts the grains in channel 0; pan = +1 in channel 1.
    let (l0, l1) = stereo_energy(-1.0);
    let (r0, r1) = stereo_energy(1.0);
    assert!(
        l0 > 5.0 * l1,
        "pan -1 favours channel 0 (ch0={l0}, ch1={l1})"
    );
    assert!(
        r1 > 5.0 * r0,
        "pan +1 favours channel 1 (ch0={r0}, ch1={r1})"
    );
}

#[test]
fn grain_windows_are_world_buffers() {
    // `getGrainWin` starts no grain on a window past the world's buffers (GrainUGens.cpp:233-236),
    // where a local number would read buffer 0; buffer 0 itself shapes the grains.
    for (envbuf, sounds) in [(1e6, false), (0.0, true)] {
        let ins = vec![u(0), c(0.03), c(440.0), c(0.0), c(envbuf), c(32.0)];
        let units = vec![
            impulse(20.0),
            UnitSpec::new("GrainSin", Rate::Audio, ins, 1),
            UnitSpec::new("Out", Rate::Audio, vec![c(0.0), u(1)], 0),
        ];
        let out = render_with_buffer(units, 1, 4800, 0, sine_buffer(4800, 44));
        assert_eq!(out.iter().any(|&s| s != 0.0), sounds, "envbufnum {envbuf}");
    }
}

#[test]
fn grain_fm_has_carrier_and_sidebands() {
    // A long FM grain (carrier 440, modulator 110, index 2) resolves the full FM sideband series at
    // 440 +/- k*110; at index 2 the first sidebands (330, 550) exceed the carrier (Bessel J1 > J0).
    let out = render(
        vec![
            impulse(1.0), // a single, long grain over the render
            UnitSpec::new(
                "GrainFM",
                Rate::Audio,
                vec![
                    u(0),
                    c(0.2),
                    c(440.0),
                    c(110.0),
                    c(2.0),
                    c(0.0),
                    c(-1.0),
                    c(32.0),
                ],
                1,
            ),
            UnitSpec::new("Out", Rate::Audio, vec![c(0.0), u(1)], 0),
        ],
        1,
        SR as usize / 4,
    );
    assert!(
        out.iter().all(|s| s.is_finite()),
        "GrainFM must stay finite"
    );
    assert!(out.iter().all(|&s| s.abs() < 3.0), "GrainFM stays bounded");
    // 495 Hz sits between the 440 and 550 components (an ~empty bin).
    let off = goertzel(&out, 495.0);
    let carrier = goertzel(&out, 440.0);
    let side = goertzel(&out, 550.0);
    assert!(
        carrier > 10.0 * off,
        "the carrier should sound (440={carrier}, 495={off})"
    );
    assert!(
        side > 10.0 * off,
        "the 550 Hz FM sideband should appear (550={side}, 495={off})"
    );
    assert!(
        side > carrier,
        "at index 2 the first sideband exceeds the carrier (550={side}, 440={carrier})"
    );
}

#[test]
fn grain_in_windows_the_input() {
    // GrainIn windows a live 440 Hz sine, so its grains ring at 440.
    let out = render(
        vec![
            impulse(20.0),
            UnitSpec::new("SinOsc", Rate::Audio, vec![c(440.0), c(0.0)], 1),
            UnitSpec::new(
                "GrainIn",
                Rate::Audio,
                vec![u(0), c(0.03), u(1), c(0.0), c(-1.0), c(32.0)],
                1,
            ),
            UnitSpec::new("Out", Rate::Audio, vec![c(0.0), u(2)], 0),
        ],
        1,
        SR as usize / 4,
    );
    assert!(
        out.iter().all(|s| s.is_finite()),
        "GrainIn must stay finite"
    );
    assert!(out.iter().all(|&s| s.abs() < 3.0), "GrainIn stays bounded");
    let at = goertzel(&out, 440.0);
    assert!(
        at > 8.0 * goertzel(&out, 660.0),
        "windows the 440 input (440={at})"
    );
    assert!(at > 0.02, "the windowed grains should sound");
}

/// Render `units` into `outs` channels over `blocks` 64-frame blocks, host input channel `ch` (bus
/// `outs + ch`) carrying `host(ch, frame)`, calling `each(controller, block)` before each block.
fn render_host(
    units: Vec<UnitSpec>,
    outs: usize,
    blocks: usize,
    host: fn(usize, usize) -> f32,
    mut each: impl FnMut(&mut plyphon::Controller, usize),
) -> Vec<f32> {
    let (mut controller, _nrt, mut world) = engine(Options {
        sample_rate: SR as f64,
        output_channels: outs,
        input_channels: 3,
        ..Options::default()
    });
    controller.add_synthdef(SynthDef {
        name: "g".to_string(),
        params: vec![],
        units,
    });
    controller
        .synth_new("g", ROOT_GROUP_ID, AddAction::Tail)
        .expect("synth_new");
    let mut out = vec![0.0; blocks * 64 * outs];
    for (b, block) in out.chunks_mut(64 * outs).enumerate() {
        each(&mut controller, b);
        let input: Vec<f32> = (0..64 * 3).map(|i| host(i % 3, b * 64 + i / 3)).collect();
        world.fill_duplex(block, outs, &input, 3);
    }
    out
}

/// Frames 16, 17, 40, 48, 63, 64, 100, 150 and 191 (left, right) of a stereo `GrainIn` from compiled
/// scsynth (ad64eee, harness dev-bufs/grains.cpp). Host channels: a trigger at 16 + 32m, `in` =
/// `(k % 7 - 3) / 10` and `-1 + k / 128`, which one `Dseq([-1, 1/128, ch2], inf)` yields on
/// envbufnum, dur and pan, pulled in that order at the trigger frame (`grain_in_at`,
/// GrainUGens.cpp:152-159).
#[test]
fn grain_in_pulls_demand_inputs_like_scsynth() {
    let mut units: Vec<_> = (0..3)
        .map(|ch| UnitSpec::new("In", Rate::Audio, vec![c(2.0 + ch as f32)], 1))
        .collect();
    let seq = vec![c(f32::INFINITY), c(-1.0), c(0.0078125), u(2)];
    units.push(UnitSpec::new("Dseq", Rate::Demand, seq, 1));
    let ins = vec![u(0), u(3), u(1), u(3), u(3), c(64.0)];
    units.push(UnitSpec::new("GrainIn", Rate::Audio, ins, 2));
    let grain = |output| InputRef::Unit { unit: 4, output };
    units.push(UnitSpec::new(
        "Out",
        Rate::Audio,
        vec![c(0.0), grain(0), grain(1)],
        0,
    ));
    let host = |ch, k| {
        [
            (k % 32 == 16) as u32 as f32,
            ((k % 7) as f32 - 3.0) / 10.0,
            -1.0 + k as f32 / 128.0,
        ][ch]
    };
    let out = render_host(units, 2, 3, host, |_, _| {});
    let picks = [16, 17, 40, 48, 63, 64, 100, 150, 191];
    let got: Vec<u32> = picks
        .iter()
        .flat_map(|&k| [0, 1].map(|o| out[2 * k + o].to_bits()))
        .collect();
    #[rustfmt::skip]
    let expected = [
        0xb6ea5bc5, 0xb538a88a, 0x00000000, 0x00000000, 0x3c0cf70e, 0x3a5e243c, 0x3cb661a2, 0x3b0ff977,
        0xbd50506a, 0xbbc68df9, 0xbd11a0b2, 0xbb8ca095, 0xbd80b77a, 0xbc33fc76, 0x00000000, 0x00000000,
        0xbe8f4dc3, 0xbdd4311b,
    ];
    assert_eq!(got, expected);
}

#[test]
fn grain_buf_plays_windowed_buffer_grains() {
    // A 4800-frame buffer holding 44 seamless cycles is a 440 Hz loop; GrainBuf reads it at rate 1
    // from pos 0, so its grains ring at 440.
    let out = render_with_buffer(
        vec![
            impulse(20.0),
            UnitSpec::new(
                "GrainBuf",
                Rate::Audio,
                vec![
                    u(0),    // trigger
                    c(0.03), // dur
                    c(0.0),  // sndbuf
                    c(1.0),  // rate
                    c(0.0),  // pos
                    c(2.0),  // interp (linear)
                    c(0.0),  // pan
                    c(-1.0), // envbufnum (default window)
                    c(32.0), // maxGrains
                ],
                1,
            ),
            UnitSpec::new("Out", Rate::Audio, vec![c(0.0), u(1)], 0),
        ],
        1,
        SR as usize / 4,
        0,
        sine_buffer(4800, 44),
    );
    assert!(
        out.iter().all(|s| s.is_finite()),
        "GrainBuf must stay finite"
    );
    assert!(out.iter().all(|&s| s.abs() < 3.0), "GrainBuf stays bounded");
    let at = goertzel(&out, 440.0);
    assert!(
        at > 8.0 * goertzel(&out, 660.0),
        "buffer grains ring at 440 (440={at})"
    );
    assert!(at > 0.02, "buffer grains should sound (440={at})");
}

#[test]
fn grain_buf_rate_transposes() {
    // Reading the 440 Hz buffer at rate 2 transposes the grains up an octave to 880.
    let out = render_with_buffer(
        vec![
            impulse(20.0),
            UnitSpec::new(
                "GrainBuf",
                Rate::Audio,
                vec![
                    u(0),
                    c(0.03),
                    c(0.0),
                    c(2.0), // rate 2 -> +1 octave
                    c(0.0),
                    c(2.0),
                    c(0.0),
                    c(-1.0),
                    c(32.0),
                ],
                1,
            ),
            UnitSpec::new("Out", Rate::Audio, vec![c(0.0), u(1)], 0),
        ],
        1,
        SR as usize / 4,
        0,
        sine_buffer(4800, 44),
    );
    let up = goertzel(&out, 880.0);
    assert!(
        up > 8.0 * goertzel(&out, 440.0),
        "rate 2 transposes to 880 (880={up})"
    );
}

#[test]
fn tgrains_centres_buffer_grains() {
    // TGrains reads the same 440 Hz buffer, always with the default sin^2 window, amp folded into the
    // gain. centerPos in seconds; rate 1 keeps the pitch at 440. A buffer number past the synth's
    // local buffers starts no grain (`GRAIN_BUF`, DelayUGens.cpp:5283-5301), so it is silent, and so
    // is a NaN `dur`, whose length takes x86's `INT_MIN`.
    let render = |bufnum, dur| {
        render_with_buffer(
            vec![
                impulse(20.0),
                UnitSpec::new(
                    "TGrains",
                    Rate::Audio,
                    vec![
                        u(0),      // trigger
                        c(bufnum), // bufnum
                        c(1.0),    // rate
                        c(0.05),   // centerPos (seconds)
                        c(dur),    // dur
                        c(0.0),    // pan
                        c(0.5),    // amp
                        c(2.0),    // interp (linear)
                    ],
                    1,
                ),
                UnitSpec::new("Out", Rate::Audio, vec![c(0.0), u(1)], 0),
            ],
            1,
            SR as usize / 4,
            0,
            sine_buffer(4800, 44),
        )
    };
    assert!(render(1e6, 0.03).iter().all(|&s| s == 0.0));
    assert!(render(0.0, f32::NAN).iter().all(|&s| s == 0.0));
    let out = render(0.0, 0.03);
    assert!(
        out.iter().all(|s| s.is_finite()),
        "TGrains must stay finite"
    );
    assert!(out.iter().all(|&s| s.abs() < 3.0), "TGrains stays bounded");
    let at = goertzel(&out, 440.0);
    assert!(
        at > 8.0 * goertzel(&out, 660.0),
        "TGrains rings at 440 (440={at})"
    );
    assert!(at > 0.02, "TGrains should sound (440={at})");
}

/// `samples` samples of `(k % 13 - 6) / 8` at 44.1 kHz, as `channels` channels.
fn ramp_buffer(samples: usize, channels: usize) -> Box<Buffer> {
    let samples = (0..samples)
        .map(|k| ((k % 13) as f32 - 6.0) / 8.0)
        .collect();
    Box::new(Buffer::from_interleaved(samples, channels, 44_100.0))
}

/// `TGrains` from compiled scsynth (ad64eee, harness dev-bufs/grains.cpp) on buffer 0, mono, and
/// buffer 1, its samples in stereo. Stereo: bufnum `Dseq([1, 0, 0], inf)` rejects the trigger at 16,
/// whose `continue` skips `prevtrig = trig` (DelayUGens.cpp:5477-5481), so it starts at 17, and
/// buffer 0 is stereo for block 2, which holds the grains (:5414-5417). Mono: a trigger every other
/// frame stops the scan at 63 grains (:5475-5476).
#[test]
fn tgrains_match_scsynth() {
    let mut units: Vec<_> = (0..3)
        .map(|ch| UnitSpec::new("In", Rate::Audio, vec![c(2.0 + ch as f32)], 1))
        .collect();
    let (inf, seq) = (c(f32::INFINITY), |items| {
        UnitSpec::new("Dseq", Rate::Demand, items, 1)
    });
    units.push(seq(vec![inf, c(1.0), c(0.0), c(0.0)]));
    units.push(seq(vec![inf, u(2)]));
    let ins = vec![u(0), u(3), c(1.0), u(4), c(0.0078125), u(1), c(0.3), c(4.0)];
    units.push(UnitSpec::new("TGrains", Rate::Audio, ins, 2));
    let grain = |output| InputRef::Unit { unit: 5, output };
    units.push(UnitSpec::new(
        "Out",
        Rate::Audio,
        vec![c(0.0), grain(0), grain(1)],
        0,
    ));
    let host = |ch, k| {
        let trig = (k % 32 == 16 || k == 17 || k == 18) as u32 as f32;
        [trig, -1.0 + k as f32 / 128.0, k as f32 / 1000.0][ch]
    };
    let out = render_host(units, 2, 4, host, |controller, b| {
        let stereo = (b == 2) as usize;
        controller
            .buffer_set(0, ramp_buffer(1024, 1 + stereo))
            .unwrap();
        controller.buffer_set(1, ramp_buffer(1024, 2)).unwrap();
    });
    let picks = [16, 17, 18, 50, 100, 130, 200, 208, 230, 255];
    let mut got: Vec<u32> = (0..20)
        .map(|i| out[2 * picks[i / 2] + i % 2].to_bits())
        .collect();
    let ins = [0.0, 0.0, 1.0, 0.25, 0.5, 0.0, 0.125, 2.0].map(c);
    let units = vec![
        UnitSpec::new("In", Rate::Audio, vec![c(1.0)], 1),
        UnitSpec::new("TGrains", Rate::Audio, [&[u(0)], &ins[1..]].concat(), 1),
        UnitSpec::new("Out", Rate::Audio, vec![c(0.0), u(1)], 0),
    ];
    let host = |_, k| (k % 2 == 0) as u32 as f32;
    let out = render_host(units, 1, 3, host, |controller, _| {
        controller.buffer_set(0, ramp_buffer(1024, 1)).unwrap();
    });
    got.extend([2, 64, 126, 127, 150, 191].map(|k| out[k].to_bits()));
    #[rustfmt::skip]
    let expected = [
        0x00000000, 0x00000000, 0xb5c6b5a3, 0xb4266c9d, 0x36781c8d, 0x34cfccba, 0x3c35ce59, 0x3a996751,
        0xbd0b5066, 0xbb4eaec0, 0x00000000, 0x00000000, 0x3c8169a6, 0xbcb1a6a9, 0x3ca34af9, 0x3c902289,
        0x3d6f5b2e, 0x3b74ff08, 0xbd35537d, 0xbd647ddd,
        0xb247e6f5, 0xb6743b83, 0x386b5e2d, 0xb6dee905, 0x3788c92d, 0xb7babc2e,
    ];
    assert_eq!(got, expected);
}

/// A 256-frame window, `k (256 - k) / 16384`, as buffer 1, or no buffer 1 when `gone`.
fn set_window(controller: &mut plyphon::Controller, gone: bool) {
    let win = (0..256).map(|k| (k * (256 - k)) as f32 / 16384.0).collect();
    match gone {
        true => controller.buffer_free(1).unwrap(),
        false => controller
            .buffer_set(1, Box::new(Buffer::from_interleaved(win, 1, SR as f64)))
            .unwrap(),
    }
}

/// `Dseq(items, inf)`.
fn dseq(items: &[f32]) -> UnitSpec {
    let ins = [f32::INFINITY].iter().chain(items).map(|&v| c(v)).collect();
    UnitSpec::new("Dseq", Rate::Demand, ins, 1)
}

/// The frames `picks` of `out`'s `outs` interleaved channels, as bits.
fn bits(out: &[f32], outs: usize, picks: &[usize]) -> Vec<u32> {
    let frame = |&k: &usize| &out[outs * k..outs * (k + 1)];
    picks.iter().flat_map(frame).map(|s| s.to_bits()).collect()
}

/// `GrainBuf` from compiled scsynth (ad64eee, harness dev-bufs/grain_units.cpp), a trigger at 4, 10,
/// 20, 30, 80, 140 and 300: float rate and start (GrainUGens.cpp:1144-1149) on 1000 frames at 44.1
/// kHz, unrounded windows, at most 3 grains, a grain kept a block past its end (:1108-1114), so the
/// trigger at 80 is dropped, a grain whose buffer 2 is stereo for block 2 only counting down
/// (:1081-1085), the infinite start at 140 keeping the slot's earlier grain (:1135-1153), and the
/// window's missing data stopping the active grains for block 3 (:454-467).
#[test]
fn grain_buf_matches_scsynth() {
    let mut units = vec![UnitSpec::new("In", Rate::Audio, vec![c(2.0)], 1)];
    let inf = f32::INFINITY;
    let seqs: [&[f32]; 4] = [
        &[-1.0, 1.0, -1.0, -1.0],
        &[0.0, 0.0, 2.0, 0.0],
        &[0.3, 0.1, 0.5, inf],
        &[0.002, 0.0105, 0.0105],
    ];
    units.extend(seqs.map(dseq));
    let ins = vec![u(0), u(4), u(2), c(1.0), u(3), c(4.0), c(0.0), u(1), c(4.0)];
    units.push(UnitSpec::new("GrainBuf", Rate::Audio, ins, 1));
    units.push(UnitSpec::new("Out", Rate::Audio, vec![c(0.0), u(5)], 0));
    let host = |_, k| [4, 10, 20, 30, 80, 140, 300].contains(&k) as u32 as f32;
    let out = render_host(units, 1, 7, host, |controller, b| {
        controller.buffer_set(0, ramp_buffer(1000, 1)).unwrap();
        let stereo = (b == 2) as usize;
        controller
            .buffer_set(2, ramp_buffer(1000, 1 + stereo))
            .unwrap();
        set_window(controller, b == 3);
    });
    #[rustfmt::skip]
    let expected = [
        0xbb0f03b8, 0xbed40198, 0x3ae10d30, 0x3ece447a, 0xbeae2629, 0x3e125922, 0x3dce5746, 0x3eead9fd,
    ];
    assert_eq!(
        bits(&out, 1, &[5, 31, 65, 82, 130, 200, 256, 300]),
        expected
    );
}

/// `GrainIn` from compiled scsynth (ad64eee, harness dev-bufs/grain_units.cpp), a trigger at 4, 10,
/// 20, 30 and 70: 100.8-sample grains seeding their windows unrounded (GrainUGens.cpp:550-552,
/// 409-420), at most 3 grains, and the window's missing data stopping the active grains for block 1
/// (:454-467).
#[test]
fn grain_in_matches_scsynth() {
    let mut units: Vec<_> = (0..2)
        .map(|ch| UnitSpec::new("In", Rate::Audio, vec![c(1.0 + ch as f32)], 1))
        .collect();
    units.push(dseq(&[-1.0, 1.0, -1.0]));
    let ins = vec![u(0), c(0.0021), u(1), c(0.0), u(2), c(4.0)];
    units.push(UnitSpec::new("GrainIn", Rate::Audio, ins, 1));
    units.push(UnitSpec::new("Out", Rate::Audio, vec![c(0.0), u(3)], 0));
    let host = |ch, k| {
        let trig = [4, 10, 20, 30, 70].contains(&k) as u32 as f32;
        [trig, ((k % 7) as f32 - 3.0) / 10.0, 0.0][ch]
    };
    let out = render_host(units, 1, 4, host, |controller, b| {
        set_window(controller, b == 1)
    });
    let expected = [
        0x3a4b71cf, 0x00000000, 0xbf064d22, 0xbe45183e, 0x00000000, 0x00000000,
    ];
    assert_eq!(bits(&out, 1, &[5, 31, 50, 128, 150, 200]), expected);
}

/// Stereo `Warp1` from compiled scsynth (ad64eee, harness dev-bufs/grain_units.cpp) at bufnum -1,
/// buffer 0 (`GET_BUF`), 100 stereo frames: each output reads its own channel, wrapping at the frame
/// count, the spawn block in float (GrainUGens.cpp:1386-1404), interp 1 at `bufData[iphase + n]`
/// (:1290-1294). With no window for block 2, grains stop at a custom window and spawn half set, to
/// play from block 4 with the slot's earlier phase and amp. Block 3's mono buffer silences the unit
/// and marks it done (`SETUP_OUT`).
#[test]
fn warp1_matches_scsynth() {
    let ins = vec![
        c(-1.0),
        c(0.5),
        c(1.0),
        c(0.0021),
        u(0),
        c(4.0),
        c(0.0),
        u(1),
    ];
    let warp = |output| InputRef::Unit { unit: 2, output };
    let units = vec![
        dseq(&[-1.0, 1.0]),
        dseq(&[1.0, 2.0, 4.0]),
        UnitSpec::new("Warp1", Rate::Audio, ins, 2),
        UnitSpec::new("Done", Rate::Control, vec![u(2)], 1),
        UnitSpec::new("K2A", Rate::Audio, vec![u(3)], 1),
        UnitSpec::new("Out", Rate::Audio, vec![c(0.0), warp(0), warp(1), u(4)], 0),
    ];
    let out = render_host(
        units,
        3,
        6,
        |_, _| 0.0,
        |controller, b| {
            let mono = (b == 3) as usize;
            controller
                .buffer_set(0, ramp_buffer(200, 2 - mono))
                .unwrap();
            set_window(controller, b == 2);
        },
    );
    assert_eq!([191, 256].map(|k| out[3 * k + 2]), [0.0, 1.0]);
    #[rustfmt::skip]
    let expected = [
        0x3b217dad, 0x3cf335c2, 0x3efcccf0, 0xbf211145, 0xbf25f384, 0x00000000, 0x00000000, 0x00000000,
        0x3f948632, 0x3f488dfa, 0xbf8b328e, 0xbdbbed72,
    ];
    let warp: Vec<f32> = out.chunks(3).flat_map(|f| [f[0], f[1]]).collect();
    assert_eq!(bits(&warp, 2, &[1, 30, 130, 192, 256, 320]), expected);
}

/// `Warp1(numChannels, bufnum, pointer, freqScale, windowSize, envbufnum, overlaps, windowRandRatio,
/// interp)` reading the 440 Hz buffer at `freq_scale`.
fn warp1(num_ch: usize, freq_scale: f32, window_rand: f32) -> UnitSpec {
    UnitSpec::new(
        "Warp1",
        Rate::Audio,
        vec![
            c(0.0),         // bufnum
            c(0.2),         // pointer (into the buffer)
            c(freq_scale),  // freqScale
            c(0.1),         // windowSize (seconds)
            c(-1.0),        // envbufnum (default window)
            c(8.0),         // overlaps
            c(window_rand), // windowRandRatio
            c(2.0),         // interp (linear)
        ],
        num_ch,
    )
}

#[test]
fn warp1_truncates_its_window_number() {
    // `(int)GRAIN_IN_AT(unit, 4, i)` (GrainUGens.cpp:1406): envbufnum -0.5 is buffer 0's window.
    let render = |envbuf| {
        let mut warp = warp1(1, 1.0, 0.0);
        warp.inputs[4] = c(envbuf);
        let out = UnitSpec::new("Out", Rate::Audio, vec![c(0.0), u(0)], 0);
        render_with_buffer(vec![warp, out], 1, 4800, 0, sine_buffer(4800, 44))
    };
    assert_eq!(render(-0.5), render(0.0));
    assert_ne!(render(-0.5), render(-1.0));
}

#[test]
fn warp1_reads_the_buffer_at_pitch() {
    // Self-triggering grains read the seamless 440 Hz buffer at freqScale 1, so the output rings at
    // 440; freqScale 2 transposes it up an octave to 880.
    let out = render_with_buffer(
        vec![
            warp1(1, 1.0, 0.0),
            UnitSpec::new("Out", Rate::Audio, vec![c(0.0), u(0)], 0),
        ],
        1,
        SR as usize / 4,
        0,
        sine_buffer(4800, 44),
    );
    assert!(out.iter().all(|s| s.is_finite()), "Warp1 must stay finite");
    assert!(out.iter().all(|&s| s.abs() < 3.0), "Warp1 stays bounded");
    let at = goertzel(&out, 440.0);
    assert!(
        at > 8.0 * goertzel(&out, 660.0),
        "Warp1 rings at 440 (440={at})"
    );
    assert!(at > 0.02, "Warp1 should sound (440={at})");

    let up = render_with_buffer(
        vec![
            warp1(1, 2.0, 0.0),
            UnitSpec::new("Out", Rate::Audio, vec![c(0.0), u(0)], 0),
        ],
        1,
        SR as usize / 4,
        0,
        sine_buffer(4800, 44),
    );
    assert!(
        goertzel(&up, 880.0) > 8.0 * goertzel(&up, 440.0),
        "freqScale 2 transposes to 880 (880={})",
        goertzel(&up, 880.0)
    );
}

#[test]
fn warp1_spreads_channels_and_randomises_windows() {
    // Two Warp1 channels run independent grain clouds over their own channels of a stereo buffer; with
    // windowRandRatio > 0 the per-channel window sizes decorrelate, so the channels are not
    // identical, yet both still carry the 440 Hz tone.
    let mono = sine_buffer(4800, 44);
    let stereo = mono.data().iter().flat_map(|&s| [s, s]).collect();
    let out = render_with_buffer(
        vec![
            warp1(2, 1.0, 0.5),
            UnitSpec::new(
                "Out",
                Rate::Audio,
                vec![
                    c(0.0),
                    InputRef::Unit { unit: 0, output: 0 },
                    InputRef::Unit { unit: 0, output: 1 },
                ],
                0,
            ),
        ],
        2,
        SR as usize / 4,
        0,
        Buffer::from_interleaved(stereo, 2, SR as f64),
    );
    assert!(out.iter().all(|s| s.is_finite()), "Warp1 must stay finite");
    let ch0: Vec<f32> = out.iter().step_by(2).copied().collect();
    let ch1: Vec<f32> = out.iter().skip(1).step_by(2).copied().collect();
    assert!(
        goertzel(&ch0, 440.0) > 0.02 && goertzel(&ch1, 440.0) > 0.02,
        "both channels carry the 440 tone"
    );
    // The channels are decorrelated (independent random window sizes), so they are not sample-identical.
    assert!(
        ch0.iter().zip(&ch1).any(|(a, b)| (a - b).abs() > 1e-4),
        "the two grain clouds should differ"
    );
}

/// Mono `TGrains` and `GrainBuf` from compiled scsynth (ad64eee, harness dev-bufs/grain_wrap.cpp)
/// on buffer 512, its sample 350 infinite, a trigger at 1 and 70. `TGrains` names it 2^32 + 512,
/// x86's `(uint32)` (DelayUGens.cpp:5477), and its first `interp`, inf, is x86's `INT_MIN`: no
/// interpolation (:5500), whose `out[chan2]` add makes the infinite sample NaN on one output
/// (:5388). The grains at 70 start 1e7 s or buffers past the end and keep each sample's wrapped
/// phase, so the linear fraction stays exact (:5362, GrainUGens.cpp:988).
#[test]
fn grains_keep_the_wrapped_phase_like_scsynth() {
    let mut units: Vec<_> = (0..3)
        .map(|ch| UnitSpec::new("In", Rate::Audio, vec![c(2.0 + ch as f32)], 1))
        .collect();
    let [big, rate, dur, zero] = [4294967808.0, 0.3, 0.001, 0.0].map(c);
    let tg = vec![u(0), big, rate, u(1), dur, zero, c(0.5), u(2)];
    let gb = vec![u(0), dur, c(512.0), rate, u(1), u(2), zero, c(-1.0), c(4.0)];
    units.extend([
        UnitSpec::new("TGrains", Rate::Audio, tg, 1),
        UnitSpec::new("GrainBuf", Rate::Audio, gb, 1),
        UnitSpec::new("Out", Rate::Audio, vec![zero, u(3), u(4)], 0),
    ]);
    let host = |ch, k| match ch {
        0 => (k == 1 || k == 70) as u32 as f32,
        1 => [1e7, 0.05][(k < 64) as usize],
        _ => [2.0, f32::INFINITY][(k < 64) as usize],
    };
    let out = render_host(units, 2, 2, host, |controller, _| {
        let mut ramp: Vec<f32> = (0..1024).map(|k| ((k + 6) % 13 - 6) as f32 / 8.0).collect();
        ramp[350] = f32::INFINITY;
        let buf = Buffer::from_interleaved(ramp, 1, SR as f64);
        controller.buffer_set(512, Box::new(buf)).unwrap();
    });
    assert!(out[2 * 20].is_nan(), "TGrains' infinite sample");
    let expected = [0xbdbdbe09, 0x3d3dbe08, 0x3db953fe, 0xbecdebe4];
    assert_eq!(bits(&out, 2, &[10, 100]), expected);
}
