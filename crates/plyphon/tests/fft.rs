//! The FFT/IFFT spectral chain: a sine analyzed by `FFT` into a packed-spectrum buffer and
//! resynthesized by `IFFT` should reconstruct the sine (after the analysis latency). Exercises the
//! `FftTables` resource threaded into `ProcessCtx` and the per-unit `aux` analysis/resynthesis rings.
//!
//! Requires the default `fft` feature (the FFT units are gated on it).

use plyphon::{
    AddAction, Buffer, Event, InputRef, Options, ROOT_GROUP_ID, Rate, SynthDef, UnitSpec, World,
    engine,
};

const SR: f64 = 48_000.0;
const FFT_SIZE: usize = 1024;

/// Render `frames` of mono audio across a few block sizes (exercising reblocking and cross-block
/// FFT/IFFT state).
fn render(world: &mut World, frames: usize) -> Vec<f32> {
    // FFT/IFFT alignment wants whole control blocks per hop; keep host buffers block-multiples.
    let sizes = [64usize, 128, 512, 256];
    let mut out = Vec::with_capacity(frames + 512);
    let mut buf = Vec::new();
    let mut i = 0;
    while out.len() < frames {
        buf.clear();
        buf.resize(sizes[i % sizes.len()], 0.0);
        i += 1;
        world.fill(&mut buf, 1);
        out.extend_from_slice(&buf);
    }
    out.truncate(frames);
    out
}

/// Goertzel magnitude of `freq` in `samples` - a single-bin DTFT for cheap pitch checks.
fn goertzel(samples: &[f32], freq: f32) -> f32 {
    let n = samples.len();
    let k = (0.5 + n as f32 * freq / SR as f32).floor();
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

/// `SinOsc.ar(freq) * amp -> FFT(buf, _, 0.5, 0, 1, FFT_SIZE) -> IFFT(_, 0, FFT_SIZE) -> Out`.
fn chain_def(freq: f32, amp: f32) -> SynthDef {
    chain_def_winsize(freq, amp, FFT_SIZE as f32)
}

/// [`chain_def`] with an explicit `winsize` (0 = "use the chain buffer's size", sclang's default).
fn chain_def_winsize(freq: f32, amp: f32, winsize: f32) -> SynthDef {
    SynthDef {
        name: "fft-chain".to_string(),
        params: vec![],
        units: vec![
            // 0: SinOsc.ar(freq).
            UnitSpec::new(
                "SinOsc",
                Rate::Audio,
                vec![InputRef::Constant(freq), InputRef::Constant(0.0)],
                1,
            ),
            // 1: SinOsc * amp.
            UnitSpec {
                name: "BinaryOpUGen".to_string(),
                rate: Rate::Audio,
                inputs: vec![
                    InputRef::Unit { unit: 0, output: 0 },
                    InputRef::Constant(amp),
                ],
                num_outputs: 1,
                special_index: 2, // multiply
            },
            // 2: FFT(buffer 0, in, hop 0.5, wintype 0, active 1, winsize FFT_SIZE) - control-rate fbufnum.
            UnitSpec::new(
                "FFT",
                Rate::Control,
                vec![
                    InputRef::Constant(0.0),
                    InputRef::Unit { unit: 1, output: 0 },
                    InputRef::Constant(0.5),
                    InputRef::Constant(0.0),
                    InputRef::Constant(1.0),
                    InputRef::Constant(winsize),
                ],
                1,
            ),
            // 3: IFFT(fbufnum, wintype 0, winsize FFT_SIZE) - audio-rate resynthesis.
            UnitSpec::new(
                "IFFT",
                Rate::Audio,
                vec![
                    InputRef::Unit { unit: 2, output: 0 },
                    InputRef::Constant(0.0),
                    InputRef::Constant(winsize),
                ],
                1,
            ),
            // 4: Out.ar(0, resynthesis).
            UnitSpec::new(
                "Out",
                Rate::Audio,
                vec![
                    InputRef::Constant(0.0),
                    InputRef::Unit { unit: 3, output: 0 },
                ],
                0,
            ),
        ],
    }
}

fn start(def: SynthDef) -> (plyphon::Controller, World) {
    let (mut controller, _nrt, world) = engine(Options {
        sample_rate: SR,
        output_channels: 1,
        ..Options::default()
    });
    // The packed-spectrum chain buffer: FFT_SIZE mono frames.
    controller
        .buffer_set(
            0,
            Box::new(Buffer::from_interleaved(vec![0.0; FFT_SIZE], 1, SR)),
        )
        .unwrap();
    controller.add_synthdef(def);
    controller
        .synth_new("fft-chain", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();
    (controller, world)
}

#[test]
fn fft_ifft_reconstructs_a_sine() {
    // A bin-aligned tone (20 bins = 937.5 Hz) so the analysis is exact; amplitude 0.5.
    let bin = SR as f32 / FFT_SIZE as f32; // 46.875 Hz
    let freq = 20.0 * bin;
    let amp = 0.5;
    let (_c, mut world) = start(chain_def(freq, amp));

    // Render past the analysis/overlap-add latency, then analyze the steady-state tail.
    let out = render(&mut world, 12_288);
    let tail = &out[8_192..];

    assert!(
        tail.iter().any(|s| s.abs() > 0.05),
        "resynthesis was silent"
    );
    assert!(
        tail.iter().all(|s| s.abs() <= 1.0),
        "resynthesis left [-1, 1]"
    );
    // The reconstructed tone dominates its neighbours and is near the input amplitude.
    let at = goertzel(tail, freq);
    let off = goertzel(tail, freq * 2.0);
    assert!(
        at > 8.0 * off,
        "expected {freq} Hz to dominate (at={at:.4}, off={off:.4})"
    );
    assert!(
        (0.1..1.0).contains(&at),
        "reconstruction amplitude {at:.4} unreasonable for input amp {amp}"
    );
}

#[test]
fn fft_winsize_zero_resolves_from_the_chain_buffer() {
    // sclang's FFT default passes winsize = 0 ("use the buffer size"); the chain must build and,
    // once the FFT_SIZE chain buffer is installed, reconstruct the tone exactly as the explicit
    // winsize does.
    let bin = SR as f32 / FFT_SIZE as f32;
    let freq = 20.0 * bin;
    let (_c, mut world) = start(chain_def_winsize(freq, 0.5, 0.0));

    let out = render(&mut world, 12_288);
    let tail = &out[8_192..];
    assert!(
        tail.iter().any(|s| s.abs() > 0.05),
        "winsize-0 resynthesis was silent"
    );
    let at = goertzel(tail, freq);
    let off = goertzel(tail, freq * 2.0);
    assert!(
        at > 8.0 * off,
        "expected {freq} Hz to dominate (at={at:.4}, off={off:.4})"
    );
}

/// `FFT(buffer 0, SinOsc.ar(440), 0.5, 0, 1, winsize)` written to the output through `K2A`, so the
/// test reads the chain signal: the buffer number on a frame, `-1` otherwise.
fn fft_signal_def(winsize: f32, watch_done: bool) -> SynthDef {
    let mut units = vec![
        UnitSpec::new(
            "SinOsc",
            Rate::Audio,
            vec![InputRef::Constant(440.0), InputRef::Constant(0.0)],
            1,
        ),
        UnitSpec::new(
            "FFT",
            Rate::Control,
            vec![
                InputRef::Constant(0.0),
                InputRef::Unit { unit: 0, output: 0 },
                InputRef::Constant(0.5),
                InputRef::Constant(0.0),
                InputRef::Constant(1.0),
                InputRef::Constant(winsize),
            ],
            1,
        ),
        UnitSpec::new(
            "K2A",
            Rate::Audio,
            vec![InputRef::Unit { unit: 1, output: 0 }],
            1,
        ),
        UnitSpec::new(
            "Out",
            Rate::Audio,
            vec![
                InputRef::Constant(0.0),
                InputRef::Unit { unit: 2, output: 0 },
            ],
            0,
        ),
    ];
    if watch_done {
        // `FreeSelfWhenDone` would never free the synth: its constructor sees the done flag the
        // failed constructor set, and frees (which `Graph_FirstCalc` undoes) and clears at once
        // (TriggerUGens.cpp:2410-2433), so `FreeSelf` watches `Done` instead.
        units.push(UnitSpec::new(
            "Done",
            Rate::Control,
            vec![InputRef::Unit { unit: 1, output: 0 }],
            1,
        ));
        let done = InputRef::Unit { unit: 4, output: 0 };
        units.push(UnitSpec::new("FreeSelf", Rate::Control, vec![done], 1));
    }
    SynthDef {
        name: "fft-signal".to_string(),
        params: vec![],
        units,
    }
}

/// Start [`fft_signal_def`] on an engine with `options`, installing a `buffer_frames` chain buffer
/// before (`buffer_first`) or after the synth starts, and render `frames` of its chain signal.
fn fft_signal(
    options: Options,
    def: SynthDef,
    buffer_frames: usize,
    buffer_first: bool,
    frames: usize,
) -> (Vec<f32>, Vec<Event>) {
    let (mut controller, mut nrt, mut world) = engine(options);
    let chain = || Box::new(Buffer::from_interleaved(vec![0.0; buffer_frames], 1, SR));
    if buffer_first {
        controller.buffer_set(0, chain()).unwrap();
    }
    controller.add_synthdef(def);
    controller
        .synth_new("fft-signal", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();
    if !buffer_first {
        world.fill(&mut [0.0; 64], 1);
        controller.buffer_set(0, chain()).unwrap();
    }
    let out = render(&mut world, frames);
    let events = std::iter::from_fn(|| nrt.poll()).collect();
    (out, events)
}

fn opts() -> Options {
    Options {
        sample_rate: SR,
        output_channels: 1,
        ..Options::default()
    }
}

#[test]
fn fft_frames_carry_the_chain_buffer_number() {
    // The control: with a usable chain buffer the FFT emits buffer 0 on its frames.
    let (out, _) = fft_signal(opts(), fft_signal_def(0.0, false), FFT_SIZE, true, 4096);
    assert!(out.contains(&0.0), "the FFT emits frames");
}

#[test]
fn a_failed_fft_constructor_leaves_the_fft_idle() {
    // `FFTBase_Ctor` fails on a window that is not a power of two (FFT_UGens.cpp:126-128), and the
    // FFT outputs `-1` (no frame).
    let (out, _) = fft_signal(opts(), fft_signal_def(1000.0, false), FFT_SIZE, true, 4096);
    assert!(out[64..].iter().all(|&s| s == -1.0), "no frames");
    // A negative or NaN buffer number (x86 casts NaN to `INT_MIN`) finds no buffer
    // (FFT_UGens.cpp:81-83), and a 32-sample buffer is not a whole number of blocks (:129-131).
    for (bufnum, samples) in [(-1.0, FFT_SIZE), (f32::NAN, FFT_SIZE), (0.0, 32)] {
        let mut def = fft_signal_def(0.0, false);
        def.units[1].inputs[0] = InputRef::Constant(bufnum);
        let (out, _) = fft_signal(opts(), def, samples, true, 4096);
        assert!(out[64..].iter().all(|&s| s == -1.0), "{bufnum}, {samples}");
    }
}

/// scsynth's chain below at the picked `IFFT.ar` samples and blocks 9-15 of `IFFT.kr`, from
/// FFT_UGens.cpp and SC_fftlib.cpp compiled at ad64eee with FFTW (harness dev-fft/fft.cpp). The
/// tests allow the rounding by which FFTW and `realfft` differ.
const PADDED_AR: [(usize, f32); 11] = [
    (576, 2.9802322e-08),
    (577, -1.4163554e-05),
    (639, 0.10660093),
    (640, -0.03661167),
    (671, 0.09468874),
    (704, 0.2265625),
    (754, -0.54944474),
    (775, 0.49718794),
    (832, 0.421875),
    (959, -0.9374823),
    (980, 1.25),
];
const PADDED_KR: [f32; 7] = [
    0.00017486745,
    0.00019258144,
    -2.971408e-05,
    -0.00017729116,
    0.00018477289,
    0.0017492927,
    0.003395556,
];

#[test]
fn a_zero_padded_chain_matches_scsynth() {
    // `FFT(0, in, 0.3, 2, active, 512)` over a 1024-sample buffer, then `IFFT.ar(_, NaN, 512)` and
    // `IFFT.kr(_, -5, 512)`. The hop truncates to 153 samples and rounds down to 128
    // (FFT_UGens.cpp:157-168); `active` is 0 for 8 blocks, whose frames still shunt the input
    // (:202-232); wintype 2 clips to Hann and NaN casts to `INT_MIN`, rectangular. The window is
    // zero-padded to the buffer, and `IFFT` leaves its time-domain frame in the buffer
    // (SC_fftlib.cpp:379-470), which the control-rate `IFFT` then transforms, one sample per block.
    let c = InputRef::Constant;
    let u = |unit, output| InputRef::Unit { unit, output };
    let fft = vec![c(0.0), u(0, 0), c(0.3), c(2.0), u(0, 1), c(512.0)];
    let units = vec![
        UnitSpec::new("In", Rate::Audio, vec![c(3.0)], 2),
        UnitSpec::new("FFT", Rate::Control, fft, 1),
        UnitSpec::new("IFFT", Rate::Audio, vec![u(1, 0), c(f32::NAN), c(512.0)], 1),
        UnitSpec::new("IFFT", Rate::Control, vec![u(1, 0), c(-5.0), c(512.0)], 1),
        UnitSpec::new("K2A", Rate::Audio, vec![u(1, 0)], 1),
        UnitSpec::new("K2A", Rate::Audio, vec![u(3, 0)], 1),
        UnitSpec::new(
            "Out",
            Rate::Audio,
            vec![c(0.0), u(2, 0), u(4, 0), u(5, 0)],
            0,
        ),
    ];
    let (mut controller, _nrt, mut world) = engine(Options {
        output_channels: 3,
        input_channels: 2,
        ..opts()
    });
    let buffer = Buffer::from_interleaved(vec![0.0; FFT_SIZE], 1, SR);
    controller.buffer_set(0, Box::new(buffer)).unwrap();
    let name = "fft-chain".to_string();
    controller.add_synthdef(SynthDef {
        name,
        params: vec![],
        units,
    });
    controller
        .synth_new("fft-chain", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();
    let input: Vec<f32> = (0..1088)
        .flat_map(|k| [((k * 37) % 101 - 50) as f32 / 64.0, (k >= 512) as u8 as f32])
        .collect();
    let mut out = vec![0.0; 3 * 1088];
    world.fill_duplex(&mut out, 3, &input, 2);

    // `K2A` starts each block at the previous block's value.
    let chain: Vec<f32> = (1..17).map(|b| out[3 * 64 * b + 1]).collect();
    assert_eq!(
        chain,
        [[-1.0; 8].as_slice(), &[-1.0, 0.0].repeat(4)].concat()
    );
    for (k, want) in PADDED_AR {
        assert!((out[3 * k] - want).abs() < 5e-7, "{k}: {}", out[3 * k]);
    }
    for (b, want) in (10..17).zip(PADDED_KR) {
        let got = out[3 * 64 * b + 2];
        assert!((got - want).abs() < 1e-8, "block {b}: {got}");
    }
}

#[test]
fn an_fft_with_a_constant_input_takes_one_sample_per_block() {
    // `m_numSamples` is 1 unless `in` is audio-rate (FFT_UGens.cpp:183-187): a 64-sample hop over
    // a 128-sample buffer takes 64 blocks. `K2A` starts each block at the previous block's value.
    let mut def = fft_signal_def(0.0, false);
    def.units[1].inputs[1] = InputRef::Constant(0.25);
    let (out, _) = fft_signal(opts(), def, 128, true, 200 * 64);
    let frames: Vec<usize> = (1..200).filter(|b| out[b * 64] >= 0.0).collect();
    assert_eq!(frames, [64, 128, 192]);
}

#[test]
fn an_fft_past_the_largest_transform_is_done() {
    // `FFTBase_Ctor` accepts a 2^19-sample buffer (FFT_UGens.cpp:78-141), `scfft_create` refuses
    // it (SC_fftlib.cpp:273-274), and `ClearFFTUnitIfMemFailed` marks the unit done.
    let (_, events) = fft_signal(opts(), fft_signal_def(0.0, true), 1 << 19, true, 256);
    assert!(events.iter().any(|e| matches!(e, Event::NodeEnded(_))));
}

#[test]
fn an_fft_started_before_its_chain_buffer_stays_idle() {
    // scsynth's `FFT_Ctor` reads the chain buffer when the synth starts; a buffer installed later
    // is never picked up.
    let (out, _) = fft_signal(opts(), fft_signal_def(0.0, false), FFT_SIZE, false, 4096);
    assert!(out[64..].iter().all(|&s| s == -1.0), "no frames");
}

#[test]
fn a_failed_fft_allocation_outputs_no_frames_and_marks_the_unit_done() {
    // A unit pool too small for the FFT's buffers: scsynth's `ClearFFTUnitIfMemFailed` keeps the
    // buffer number `FFTBase_Ctor` output, which `K2A` starts from, switches the unit to
    // `FFT_ClearUnitOutputs` (`-1`, so no downstream unit sees a frame) and sets its done flag,
    // which `Done` reads.
    let small = Options {
        unit_pool_bytes: 1024,
        ..opts()
    };
    let (out, _) = fft_signal(small, fft_signal_def(0.0, false), FFT_SIZE, true, 4096);
    assert_eq!(out[0], 0.0, "buffer 0 from the constructor");
    assert!(out[64..].iter().all(|&s| s == -1.0), "no frames");

    let (_, events) = fft_signal(small, fft_signal_def(0.0, true), FFT_SIZE, true, 256);
    assert!(
        events.iter().any(|e| matches!(e, Event::NodeEnded(_))),
        "the watcher frees the synth"
    );
}

/// `chain_def_winsize` with window type `wintype` on both the `FFT` and the `IFFT`.
fn chain_def_wintype(freq: f32, winsize: f32, wintype: f32) -> SynthDef {
    let mut def = chain_def_winsize(freq, 0.5, winsize);
    def.units[2].inputs[3] = InputRef::Constant(wintype);
    def.units[3].inputs[1] = InputRef::Constant(wintype);
    def
}

/// Run `def` over a `frames`-frame chain buffer for four frames and return the second half.
fn chain_tail(def: SynthDef, frames: usize) -> Vec<f32> {
    let (mut controller, _nrt, mut world) = engine(opts());
    controller
        .buffer_set(
            0,
            Box::new(Buffer::from_interleaved(vec![0.0; frames], 1, SR)),
        )
        .unwrap();
    controller.add_synthdef(def);
    controller
        .synth_new("fft-chain", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();
    let out = render(&mut world, 4 * frames);
    out[2 * frames..].to_vec()
}

#[test]
fn fft_ifft_size_themselves_from_large_chain_buffers() {
    // With `winsize = 0` each unit allocates exactly what the buffer needs, up to scsynth's largest
    // FFT (`SC_FFT_ABSOLUTE_MAXSIZE`, 262144), which the engine plans for up front.
    let freq = 20.0 * SR as f32 / FFT_SIZE as f32; // bin-aligned for every size here
    for frames in [16_384, 262_144] {
        let tail = chain_tail(chain_def_wintype(freq, 0.0, 0.0), frames);
        let at = goertzel(&tail, freq);
        let off = goertzel(&tail, freq * 2.0);
        assert!(
            at > 8.0 * off && at > 0.05,
            "{frames} frames: expected {freq} Hz to dominate (at={at:.4}, off={off:.4})"
        );
    }
}

#[test]
fn a_rectangular_window_resynthesizes_the_tone() {
    // `wintype = -1` applies no window at either end; the engine keeps no table for it, and both
    // units treat the missing window as all ones.
    let freq = 20.0 * SR as f32 / FFT_SIZE as f32;
    let tail = chain_tail(chain_def_wintype(freq, FFT_SIZE as f32, -1.0), FFT_SIZE);
    let at = goertzel(&tail, freq);
    let off = goertzel(&tail, freq * 2.0);
    assert!(
        at > 8.0 * off && at > 0.05,
        "expected {freq} Hz to dominate (at={at:.4}, off={off:.4})"
    );
}

#[test]
fn pv_magmul_filters_a_tone_through_the_chain() {
    // `FFT(sine) -> PV_MagMul(A, B) -> IFFT`, where B (buffer 1) is a flat magnitude mask. PV_MagMul
    // reads B while rewriting A in place (the two-buffer `buffer_pair_mut` seam), so the chain still
    // resynthesizes the tone. Proves the cross-buffer PV pattern end to end.
    let bin = SR as f32 / FFT_SIZE as f32;
    let freq = 16.0 * bin;
    let def = SynthDef {
        name: "pv-chain".to_string(),
        params: vec![],
        units: vec![
            UnitSpec::new(
                "SinOsc",
                Rate::Audio,
                vec![InputRef::Constant(freq), InputRef::Constant(0.0)],
                1,
            ),
            UnitSpec {
                name: "BinaryOpUGen".to_string(),
                rate: Rate::Audio,
                inputs: vec![
                    InputRef::Unit { unit: 0, output: 0 },
                    InputRef::Constant(0.5),
                ],
                num_outputs: 1,
                special_index: 2,
            },
            // 2: FFT into buffer 0 (A).
            UnitSpec::new(
                "FFT",
                Rate::Control,
                vec![
                    InputRef::Constant(0.0),
                    InputRef::Unit { unit: 1, output: 0 },
                    InputRef::Constant(0.5),
                    InputRef::Constant(0.0),
                    InputRef::Constant(1.0),
                    InputRef::Constant(FFT_SIZE as f32),
                ],
                1,
            ),
            // 3: PV_MagMul(A = fbufnum from FFT, B = buffer 1, a static mask).
            UnitSpec::new(
                "PV_MagMul",
                Rate::Control,
                vec![
                    InputRef::Unit { unit: 2, output: 0 },
                    InputRef::Constant(1.0),
                ],
                1,
            ),
            // 4: IFFT of the filtered buffer.
            UnitSpec::new(
                "IFFT",
                Rate::Audio,
                vec![
                    InputRef::Unit { unit: 3, output: 0 },
                    InputRef::Constant(0.0),
                    InputRef::Constant(FFT_SIZE as f32),
                ],
                1,
            ),
            UnitSpec::new(
                "Out",
                Rate::Audio,
                vec![
                    InputRef::Constant(0.0),
                    InputRef::Unit { unit: 4, output: 0 },
                ],
                0,
            ),
        ],
    };

    let (mut controller, _nrt, mut world) = engine(Options {
        sample_rate: SR,
        output_channels: 1,
        ..Options::default()
    });
    // A: the live FFT chain buffer; B: a flat magnitude mask (all ones) at buffer 1.
    controller
        .buffer_set(
            0,
            Box::new(Buffer::from_interleaved(vec![0.0; FFT_SIZE], 1, SR)),
        )
        .unwrap();
    controller
        .buffer_set(
            1,
            Box::new(Buffer::from_interleaved(vec![1.0; FFT_SIZE], 1, SR)),
        )
        .unwrap();
    controller.add_synthdef(def);
    controller
        .synth_new("pv-chain", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();

    let out = render(&mut world, 12_288);
    let tail = &out[8_192..];
    assert!(tail.iter().any(|s| s.abs() > 0.01), "PV chain was silent");
    assert!(
        tail.iter().all(|s| s.abs() <= 4.0),
        "PV chain output ran away"
    );
    let at = goertzel(tail, freq);
    let off = goertzel(tail, freq * 3.0);
    assert!(
        at > 8.0 * off,
        "PV_MagMul chain should still sound {freq} Hz (at={at:.4}, off={off:.4})"
    );
}

#[test]
fn pv_magsquared_keeps_the_tone_through_the_polar_path() {
    // `FFT(sine) -> PV_MagSquared -> IFFT`. PV_MagSquared converts the frame to polar, squares each
    // bin's magnitude, and leaves the phases; IFFT then converts back to complex (the coord round
    // trip). The tone's bin stays the only non-null one, so the chain still resynthesizes `freq`.
    // This is the first *polar* `PV_*` unit, exercising the shared `pv::to_polar`/`to_complex` seam.
    let bin = SR as f32 / FFT_SIZE as f32;
    let freq = 16.0 * bin;
    let def = SynthDef {
        name: "pv-sq".to_string(),
        params: vec![],
        units: vec![
            UnitSpec::new(
                "SinOsc",
                Rate::Audio,
                vec![InputRef::Constant(freq), InputRef::Constant(0.0)],
                1,
            ),
            // A small amplitude keeps the squared magnitudes bounded.
            UnitSpec {
                name: "BinaryOpUGen".to_string(),
                rate: Rate::Audio,
                inputs: vec![
                    InputRef::Unit { unit: 0, output: 0 },
                    InputRef::Constant(0.02),
                ],
                num_outputs: 1,
                special_index: 2,
            },
            // 2: FFT into buffer 0.
            UnitSpec::new(
                "FFT",
                Rate::Control,
                vec![
                    InputRef::Constant(0.0),
                    InputRef::Unit { unit: 1, output: 0 },
                    InputRef::Constant(0.5),
                    InputRef::Constant(0.0),
                    InputRef::Constant(1.0),
                    InputRef::Constant(FFT_SIZE as f32),
                ],
                1,
            ),
            // 3: PV_MagSquared on the frame (the polar conversion).
            UnitSpec::new(
                "PV_MagSquared",
                Rate::Control,
                vec![InputRef::Unit { unit: 2, output: 0 }],
                1,
            ),
            // 4: IFFT (converts back to complex first).
            UnitSpec::new(
                "IFFT",
                Rate::Audio,
                vec![
                    InputRef::Unit { unit: 3, output: 0 },
                    InputRef::Constant(0.0),
                    InputRef::Constant(FFT_SIZE as f32),
                ],
                1,
            ),
            UnitSpec::new(
                "Out",
                Rate::Audio,
                vec![
                    InputRef::Constant(0.0),
                    InputRef::Unit { unit: 4, output: 0 },
                ],
                0,
            ),
        ],
    };

    let (mut controller, _nrt, mut world) = engine(Options {
        sample_rate: SR,
        output_channels: 1,
        ..Options::default()
    });
    controller
        .buffer_set(
            0,
            Box::new(Buffer::from_interleaved(vec![0.0; FFT_SIZE], 1, SR)),
        )
        .unwrap();
    controller.add_synthdef(def);
    controller
        .synth_new("pv-sq", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();

    let out = render(&mut world, 12_288);
    let tail = &out[8_192..];
    assert!(
        tail.iter().all(|s| s.is_finite()),
        "the polar round trip produced non-finite output"
    );
    assert!(
        tail.iter().any(|s| s.abs() > 1e-4),
        "PV_MagSquared chain was silent"
    );
    let at = goertzel(tail, freq);
    let off = goertzel(tail, freq * 3.0);
    assert!(
        at > 8.0 * off,
        "PV_MagSquared chain should still sound {freq} Hz (at={at:.5}, off={off:.5})"
    );
}
