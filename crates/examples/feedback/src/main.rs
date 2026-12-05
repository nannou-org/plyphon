//! Feedback FM: oscillators modulated by their own output, through a per-synth feedback bus.
//!
//! Each voice frequency-modulates a sine with its *own* output, read back a block late through
//! `LocalIn`/`LocalOut` (scsynth's local buffers). A slow LFO sweeps each voice's modulation index,
//! so the timbre breathes from a pure tone to a bright, hollow one and back. The sine stays bounded,
//! so the feedback only reshapes the spectrum - it never runs away. Each voice has its own private
//! feedback bus, so the three voices of the chord evolve independently.
//!
//! ```text
//! LocalIn.ar(1) ─►(× depth)─► freq ─► SinOsc.ar(freq) ─┬─► LocalOut.ar  (feed back)
//!        ▲ last block's output   freq = base + idx·fb   └─► × amp ─► Out
//!        └────────────────────────────────────────────────┘   idx = LFO 0..FB_INDEX
//! ```
//! `LocalIn` is calc-ordered before `LocalOut`, so it reads the value `LocalOut` wrote on the
//! previous block - the one-block feedback delay. `SinOsc`'s frequency input is read per sample, so
//! the feedback modulates frequency at audio rate. The voices never free, so (like `example-sine`)
//! there is no NRT work; only the `World` is kept. Identical on native and web.

use plyphon::{
    AddAction, InputRef, Options, Param, ROOT_GROUP_ID, Rate, SynthDef, SynthDefHeader, UnitSpec,
    World, engine,
};

/// The chord: `(frequency Hz, modulation-index LFO rate Hz)`. Unrelated LFO rates make the voices
/// breathe out of step.
const VOICES: [(f32, f32); 3] = [
    (110.00, 0.07), // A2
    (165.00, 0.11), // E3
    (220.00, 0.13), // A3
];
/// Peak self-FM modulation index (depth = index * frequency). Kept moderate so the tone brightens
/// rather than turning chaotic.
const FB_INDEX: f32 = 0.3;
/// Per-voice amplitude (three voices sum into one output).
const AMP: f32 = 0.15;
/// Master gain applied in the cpal callback.
const GAIN: f32 = 0.8;

/// Build a `World` already playing the feedback-FM chord. Each `(freq, lfo)` spawns one `fbvoice`.
fn build(sample_rate: f32, channels: usize) -> World {
    let channels = channels.max(1);
    let (mut controller, _nrt, world) = engine(Options {
        sample_rate: sample_rate as f64,
        output_channels: channels,
        ..Options::default()
    });

    // One local audio bus channel, as sclang declares for `LocalIn.ar(1)`.
    let num_local_audio_bus_channels = 1;
    let header = SynthDefHeader {
        num_local_audio_bus_channels,
        ..Default::default()
    };
    controller.add_synthdef_header(fbvoice_def(channels), header);
    for (freq, lfo) in VOICES {
        if let Ok(voice) = controller.synth_new("fbvoice", ROOT_GROUP_ID, AddAction::Tail) {
            let _ = controller.set_control(voice, 0, freq); // parameter 0 = freq
            let _ = controller.set_control(voice, 1, lfo); // parameter 1 = LFO rate
        }
    }

    // The voices play forever and never free, so there is no NRT cleanup: keep only the `World`.
    world
}

/// `fbvoice`: a sine frequency-modulated by its own one-block-delayed output, the modulation index
/// swept by a slow LFO. Parameters: `freq` (0) and `lfoRate` (1).
fn fbvoice_def(channels: usize) -> SynthDef {
    let mut out_inputs = vec![InputRef::Constant(0.0)];
    for _ in 0..channels {
        out_inputs.push(InputRef::Unit { unit: 7, output: 0 });
    }
    SynthDef {
        name: "fbvoice".to_string(),
        params: vec![
            Param::control("freq", 220.0),
            Param::control("lfoRate", 0.1),
        ],
        units: vec![
            // 0: LocalIn.ar(1) - this voice's output from the previous block.
            UnitSpec::new("LocalIn", Rate::Audio, vec![InputRef::Constant(0.0)], 1),
            // 1: SinOsc.kr(lfoRate) - the slow index LFO (-1..1).
            UnitSpec::new(
                "SinOsc",
                Rate::Control,
                vec![InputRef::Param(1), InputRef::Constant(0.0)],
                1,
            ),
            // 2: MulAdd.kr(lfo, FB_INDEX/2, FB_INDEX/2) - map the LFO to a 0..FB_INDEX index.
            UnitSpec::new(
                "MulAdd",
                Rate::Control,
                vec![
                    InputRef::Unit { unit: 1, output: 0 },
                    InputRef::Constant(FB_INDEX * 0.5),
                    InputRef::Constant(FB_INDEX * 0.5),
                ],
                1,
            ),
            // 3: depth = index * freq  (Hz of frequency deviation; BinaryOpUGen multiply).
            UnitSpec {
                name: "BinaryOpUGen".to_string(),
                rate: Rate::Control,
                inputs: vec![InputRef::Unit { unit: 2, output: 0 }, InputRef::Param(0)],
                num_outputs: 1,
                special_index: 2, // multiply
            },
            // 4: freq = depth*feedback + base  (MulAdd.ar; freq is audio-rate -> per-sample FM).
            UnitSpec::new(
                "MulAdd",
                Rate::Audio,
                vec![
                    InputRef::Unit { unit: 0, output: 0 },
                    InputRef::Unit { unit: 3, output: 0 },
                    InputRef::Param(0),
                ],
                1,
            ),
            // 5: SinOsc.ar(freq) - the self-modulated oscillator.
            UnitSpec::new(
                "SinOsc",
                Rate::Audio,
                vec![
                    InputRef::Unit { unit: 4, output: 0 },
                    InputRef::Constant(0.0),
                ],
                1,
            ),
            // 6: LocalOut.ar(osc) - feed the oscillator back for next block.
            UnitSpec::new(
                "LocalOut",
                Rate::Audio,
                vec![InputRef::Unit { unit: 5, output: 0 }],
                0,
            ),
            // 7: MulAdd.ar(osc, AMP, 0) - per-voice amplitude.
            UnitSpec::new(
                "MulAdd",
                Rate::Audio,
                vec![
                    InputRef::Unit { unit: 5, output: 0 },
                    InputRef::Constant(AMP),
                    InputRef::Constant(0.0),
                ],
                1,
            ),
            // 8: Out.ar(0, voice) on every channel.
            UnitSpec::new("Out", Rate::Audio, out_inputs, 0),
        ],
    }
}

fn main() {
    #[cfg(target_arch = "wasm32")]
    console_error_panic_hook::set_once();

    // cpal's AudioWorklet backend re-instantiates this module on the audio thread, re-running
    // `main` there; only set up audio on the main browser thread.
    if example_audio::on_worklet_thread() {
        return;
    }

    #[cfg(not(target_arch = "wasm32"))]
    println!("feedback-FM chord breathing for 15s...");

    let stream = example_audio::play(GAIN, |sample_rate, channels| {
        let mut world = build(sample_rate as f32, channels);
        move |out: &mut [f32], channels: usize| world.fill(out, channels)
    });
    example_audio::keep_alive(stream, 15);
}
