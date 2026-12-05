//! Exercise the panning / spatial units (`LinPan2`, `Balance2`, `XFade2`, `LinXFade2`, `Rotate2`)
//! with steady `DC` sources, checking the per-channel gains scsynth produces.

use plyphon::{
    AddAction, InputRef, Options, Param, ROOT_GROUP_ID, Rate, SynthDef, UnitSpec, engine,
};

const SR: f32 = 48_000.0;

fn dc(v: f32) -> UnitSpec {
    UnitSpec::new("DC", Rate::Audio, vec![InputRef::Constant(v)], 1)
}

/// Render `channels` interleaved outputs of `units` (last unit an `Out`), returning the steady value
/// per channel (sampled well after the start).
fn steady(units: Vec<UnitSpec>, channels: usize) -> Vec<f32> {
    let (mut controller, _nrt, mut world) = engine(Options {
        sample_rate: SR as f64,
        output_channels: channels,
        ..Options::default()
    });
    controller.add_synthdef(SynthDef {
        name: "p".to_string(),
        params: vec![],
        units,
    });
    controller
        .synth_new("p", ROOT_GROUP_ID, AddAction::Tail)
        .expect("synth_new");
    let mut buf = vec![0.0f32; 256 * channels];
    world.fill(&mut buf, channels);
    // The last frame, per channel.
    (0..channels)
        .map(|c| buf[(256 - 1) * channels + c])
        .collect()
}

fn out2(unit: u32) -> UnitSpec {
    UnitSpec::new(
        "Out",
        Rate::Audio,
        vec![
            InputRef::Constant(0.0),
            InputRef::Unit { unit, output: 0 },
            InputRef::Unit { unit, output: 1 },
        ],
        0,
    )
}

fn out1(unit: u32) -> UnitSpec {
    UnitSpec::new(
        "Out",
        Rate::Audio,
        vec![InputRef::Constant(0.0), InputRef::Unit { unit, output: 0 }],
        0,
    )
}

fn close(a: f32, b: f32) {
    assert!((a - b).abs() < 1e-3, "expected {b}, got {a}");
}

#[test]
fn lin_pan2_splits_linearly() {
    let mk = |pos: f32| {
        steady(
            vec![
                dc(1.0),
                UnitSpec::new(
                    "LinPan2",
                    Rate::Audio,
                    vec![
                        InputRef::Unit { unit: 0, output: 0 },
                        InputRef::Constant(pos),
                        InputRef::Constant(1.0),
                    ],
                    2,
                ),
                out2(1),
            ],
            2,
        )
    };
    let l = mk(-1.0);
    close(l[0], 1.0);
    close(l[1], 0.0);
    let c = mk(0.0);
    close(c[0], 0.5);
    close(c[1], 0.5);
    let r = mk(1.0);
    close(r[0], 0.0);
    close(r[1], 1.0);
}

#[test]
fn balance2_is_equal_power() {
    let mk = |pos: f32| {
        steady(
            vec![
                dc(1.0),
                dc(1.0),
                UnitSpec::new(
                    "Balance2",
                    Rate::Audio,
                    vec![
                        InputRef::Unit { unit: 0, output: 0 },
                        InputRef::Unit { unit: 1, output: 0 },
                        InputRef::Constant(pos),
                        InputRef::Constant(1.0),
                    ],
                    2,
                ),
                out2(2),
            ],
            2,
        )
    };
    // Centre: both channels at the equal-power 0.707.
    let c = mk(0.0);
    close(c[0], std::f32::consts::FRAC_1_SQRT_2);
    close(c[1], std::f32::consts::FRAC_1_SQRT_2);
    let l = mk(-1.0);
    close(l[0], 1.0);
    close(l[1], 0.0);
    let r = mk(1.0);
    close(r[0], 0.0);
    close(r[1], 1.0);
}

#[test]
fn xfade2_equal_power_crossfade() {
    // XFade2(DC(1), DC(-1), pos): -1 -> +1 (all A), +1 -> -1 (all B), 0 -> ~0.
    let mk = |pos: f32| {
        steady(
            vec![
                dc(1.0),
                dc(-1.0),
                UnitSpec::new(
                    "XFade2",
                    Rate::Audio,
                    vec![
                        InputRef::Unit { unit: 0, output: 0 },
                        InputRef::Unit { unit: 1, output: 0 },
                        InputRef::Constant(pos),
                        InputRef::Constant(1.0),
                    ],
                    1,
                ),
                out1(2),
            ],
            1,
        )[0]
    };
    close(mk(-1.0), 1.0);
    close(mk(1.0), -1.0);
    close(mk(0.0), 0.0);
}

#[test]
fn xfade2_kr_reads_control_rate_inputs() {
    // At pan 1, `XFade2.kr(Line.kr(0, 0, 1), 0.25, 1)` passes 0.25, reading its inputs as scsynth's
    // `ZIN` does (Oceanode's grain trigger `XFade2.kr(Dust.kr, Impulse.kr, pan)`).
    let [zero, b, pan] = [0.0, 0.25, 1.0].map(InputRef::Constant);
    let u = |unit| InputRef::Unit { unit, output: 0 };
    let line = UnitSpec::new("Line", Rate::Control, vec![zero, zero, pan, zero], 1);
    let fade = UnitSpec::new("XFade2", Rate::Control, vec![u(0), b, pan], 1);
    let dc = UnitSpec::new("DC", Rate::Audio, vec![u(1)], 1);
    assert_eq!(steady(vec![line, fade, dc, out1(2)], 1), [0.25]);
}

#[test]
fn lin_xfade2_linear_crossfade() {
    // LinXFade2(DC(0), DC(1), pos): amp = pos*0.5+0.5; out = amp.
    let mk = |pos: f32| {
        steady(
            vec![
                dc(0.0),
                dc(1.0),
                UnitSpec::new(
                    "LinXFade2",
                    Rate::Audio,
                    vec![
                        InputRef::Unit { unit: 0, output: 0 },
                        InputRef::Unit { unit: 1, output: 0 },
                        InputRef::Constant(pos),
                    ],
                    1,
                ),
                out1(2),
            ],
            1,
        )[0]
    };
    close(mk(-1.0), 0.0);
    close(mk(0.0), 0.5);
    close(mk(1.0), 1.0);
}

#[test]
fn rotate2_rotates_the_field() {
    // Rotate2(DC(1), DC(0), pos): out_x = cos(pi*pos), out_y = -sin(pi*pos).
    let mk = |pos: f32| {
        steady(
            vec![
                dc(1.0),
                dc(0.0),
                UnitSpec::new(
                    "Rotate2",
                    Rate::Audio,
                    vec![
                        InputRef::Unit { unit: 0, output: 0 },
                        InputRef::Unit { unit: 1, output: 0 },
                        InputRef::Constant(pos),
                    ],
                    2,
                ),
                out2(2),
            ],
            2,
        )
    };
    let z = mk(0.0);
    close(z[0], 1.0);
    close(z[1], 0.0);
    // pos = 0.5 -> quarter turn: x -> 0, y -> -1.
    let q = mk(0.5);
    close(q[0], 0.0);
    close(q[1], -1.0);
}

/// Samples 0, 1, 31 and 47 of each output over four 48-sample blocks, from compiled scsynth
/// (ad64eee, nova-simd SSE): mode 0 is audio rate with a control-rate `pos`, mode 1 audio rate with
/// an audio-rate `pos`, mode 2 control rate, mode 3 audio rate with a `pos` of 3e9. Inputs:
/// `a = (k % 7 - 3) / 10` and `b = (k % 5 - 2) / 10` at frame `k`, a control-rate `pos` 0.25 then
/// -0.6 from block 2, an audio-rate `pos` `(k % 9 - 4) / 5`, and `level` 0.8 then -0.5 from block 3.
#[rustfmt::skip]
const STEREO: [(&str, u32, &[u32]); 16] = [
    ("Pan2", 0, &[
        0xbe088975, 0xbdb60c9c, 0x00000000, 0x3db60c9c, 0xbe4c578c, 0xbe083a5d, 0x00000000, 0x3e083a5d,
        0x3e088975, 0xbe088975, 0xbd360c9c, 0x3d360c9c, 0x3e4c578c, 0xbe4c578c, 0xbd883a5d, 0x3d883a5d,
        0x3db60c9c, 0x3e0a8fb5, 0xbe04dcc2, 0x00000000, 0x3e083a5d, 0x3e49ab23, 0xbda1f3ea, 0x00000000,
        0x3d9bce39, 0x3e1687e8, 0x3c3904e7, 0x3d383527, 0x3ccab567, 0x3d43d898, 0x3b70b774, 0x3c6fa923,
    ]),
    ("Pan2", 1, &[
        0xbe72ba79, 0xbe1bce39, 0x00000000, 0x3e12015d, 0xbd19ee28, 0xbd4ab567, 0x00000000, 0x3d94ac8d,
        0x3e46d89f, 0xbe2dc751, 0xbccab567, 0x3d409097, 0x3e106c72, 0xbe2dc751, 0xbd9bce39, 0x3d84906a,
        0x3d94ac8d, 0x3d98080d, 0xbe1bce39, 0x00000000, 0x3e12015d, 0x3e69b556, 0xbd4ab567, 0x00000000,
        0x3da1d1a6, 0x3e1687e9, 0x3c09932e, 0x3d2c9ef4, 0x3c4d3d8a, 0x3d43d898, 0x3c09932e, 0x3cafc6ae,
    ]),
    ("Pan2", 2, &[
        0xbe088975, 0xbe4c578c, 0x3e088975, 0x3e4c578c, 0x3db60c9c, 0x3e083a5d, 0x3d9bce39, 0x3ccab567,
    ]),
    ("Pan2", 3, &[
        0xbe75c290, 0xbe23d70b, 0x00000000, 0x3e23d70b, 0x80000000, 0x80000000, 0x00000000, 0x00000000,
        0x3e75c290, 0xbe75c290, 0xbda3d70b, 0x3da3d70b, 0x00000000, 0x80000000, 0x80000000, 0x00000000,
        0x3e23d70b, 0x3e75c290, 0xbe23d70b, 0x00000000, 0x00000000, 0x00000000, 0x80000000, 0x00000000,
        0x3da3d70b, 0x3e1e4b18, 0x3c428f72, 0x3d41b4eb, 0x00000000, 0x00000000, 0x80000000, 0x80000000,
    ]),
    ("LinPan2", 0, &[
        0xbdb851ec, 0xbd75c290, 0x00000000, 0x3d75c290, 0xbe19999a, 0xbdcccccd, 0x00000000, 0x3dcccccd,
        0x3db851ec, 0xbdb851ec, 0xbcf5c290, 0x3cf5c290, 0x3e19999a, 0xbe19999a, 0xbd4ccccd, 0x3d4ccccd,
        0x3d75c290, 0x3dbcac09, 0xbdd4d243, 0x00000000, 0x3dcccccd, 0x3e176c8c, 0xbd65b7a3, 0x00000000,
        0x3d83126f, 0x3dfd44f3, 0x3c1ba5f2, 0x3d1af722, 0x3c83126f, 0x3cfd44f3, 0x3b1ba5f2, 0x3c1af722,
    ]),
    ("LinPan2", 1, &[
        0xbe5d2f1c, 0xbe03126f, 0x00000000, 0x3de56042, 0xbcc49ba6, 0xbd03126f, 0x00000000, 0x3d449ba7,
        0x3e1374bd, 0xbdf5c290, 0xbc83126d, 0x3d03126f, 0x3dc49ba7, 0xbdf5c290, 0xbd83126f, 0x3d449ba7,
        0x3d449ba7, 0x3d449ba4, 0xbe03126f, 0x00000000, 0x3de56042, 0x3e449ba7, 0xbd03126f, 0x00000000,
        0x3d9374bd, 0x3dfd44f3, 0x3bc28f72, 0x3d07983e, 0x3c03126f, 0x3cfd44f2, 0x3bc28f72, 0x3c6872b3,
    ]),
    ("LinPan2", 2, &[
        0xbdb851ec, 0xbe19999a, 0x3db851ec, 0x3e19999a, 0x3d75c290, 0x3dcccccd, 0x3d83126f, 0x3c83126f,
    ]),
    ("Balance2", 0, &[
        0xbe088975, 0xbdb60c9c, 0x00000000, 0x3db60c9c, 0xbe083a5d, 0xbd883a5d, 0xbd883a5d, 0x00000000,
        0x3e088975, 0xbe088975, 0xbd360c9c, 0x3d360c9c, 0x3d883a5d, 0x3e083a5d, 0x3e083a5d, 0xbe083a5d,
        0x3db60c9c, 0x3e0a8fb5, 0xbe04dcc2, 0x00000000, 0xbd883a5d, 0x00000000, 0x00000000, 0x3cd1d67a,
        0x3d9bce39, 0x3e1687e8, 0x3c3904e7, 0x3d383527, 0x3d4ab567, 0xbd43d898, 0x3b207a4d, 0x3c6fa923,
    ]),
    ("Balance2", 1, &[
        0xbe72ba79, 0xbe1bce39, 0x00000000, 0x3e12015d, 0xbccd3d8a, 0xbccab567, 0xbd67b46b, 0x00000000,
        0x3e46d89f, 0xbe2dc751, 0xbccab567, 0x3d409097, 0x3d409097, 0x3de7b46b, 0x3e1bce39, 0xbe04906a,
        0x3d94ac8d, 0x3d98080d, 0xbe1bce39, 0x00000000, 0xbd92015d, 0x00000000, 0x00000000, 0x3da1d1a6,
        0x3da1d1a6, 0x3e1687e9, 0x3c09932e, 0x3d2c9ef4, 0x3ccd3d8a, 0xbd43d898, 0x3bb76ee8, 0x3cafc6ae,
    ]),
    ("Balance2", 2, &[
        0xbe088975, 0xbe083a5d, 0x3e088975, 0x3d883a5d, 0x3db60c9c, 0xbd883a5d, 0x3d9bce39, 0x3d4ab567,
    ]),
    ("XFade2", 0, &[
        0xbe8861e9, 0xbe1f237c, 0xbd883a5d, 0x3db60c9c, 0x3e4ca6a4, 0xb99e3000, 0x3db56e6c, 0xbdb56e6c,
        0x3cb748fc, 0x3e0a8fb5, 0xbe04dcc2, 0x3cd1d67a, 0x3e009476, 0x3dcb2384, 0x3c61237a, 0x3d741f70,
    ]),
    ("XFade2", 1, &[
        0xbe863115, 0xbe3524e6, 0xbd67b46b, 0x3e12015d, 0x3e76fcc5, 0xbd67b46e, 0x3e02778c, 0xbda8d888,
        0x3aaacc00, 0x3d98080d, 0xbe1bce39, 0x3da1d1a6, 0x3dd52108, 0x3dcb2386, 0x3c654aa2, 0x3d824126,
    ]),
    ("XFade2", 2, &[
        0xbe8861e9, 0x3e4ca6a4, 0x3cb748fc, 0x3e009476,
    ]),
    ("LinXFade2", 0, &[
        0xbe733334, 0xbe0ccccd, 0xbd800000, 0x3d99999a, 0x3e333334, 0x3c4cccc8, 0x3db33333, 0xbdb33333,
        0x3c4cccd0, 0x3debd70b, 0xbe05036a, 0x3cab17e7, 0x3df5c290, 0x3df5c291, 0xbe8f5c29, 0xbdccccce,
    ]),
    ("LinXFade2", 1, &[
        0xbe947ae2, 0xbe3851ec, 0xbd4ccccd, 0x3e0f5c29, 0x3e6147ae, 0xbd4cccd0, 0x3e0f5c2a, 0xbda3d70b,
        0xbc23d710, 0x3d75c290, 0xbe23d70a, 0x3db851eb, 0x3de147ae, 0x3df5c290, 0xbe800000, 0xbdcccccd,
    ]),
    ("LinXFade2", 2, &[
        0xbe733334, 0x3e333333, 0x3c4cccd0, 0x3df5c290,
    ]),
];

#[test]
fn stereo_pans_match_scsynth() {
    let (u, c) = (
        |unit| InputRef::Unit { unit, output: 0 },
        InputRef::Constant,
    );
    for (name, mode, expected) in STEREO {
        let (mut controller, _nrt, mut world) = engine(Options {
            block_size: 48,
            input_channels: 3,
            ..Options::default()
        });
        let pos = [InputRef::Param(0), u(2), InputRef::Param(0), c(3e9)][mode as usize];
        let mut inputs = vec![u(0), u(1), pos, InputRef::Param(1)];
        if name.ends_with("Pan2") {
            inputs.remove(1);
        }
        inputs.truncate(if name == "LinXFade2" { 3 } else { 4 });
        let outs = if name.contains("Fade") { 1 } else { 2 };
        let rate = if mode == 2 {
            Rate::Control
        } else {
            Rate::Audio
        };
        let mut units: Vec<_> = (2..5)
            .map(|ch| UnitSpec::new("In", Rate::Audio, vec![c(ch as f32)], 1))
            .collect();
        if mode == 2 {
            units.extend((0..2).map(|ch| UnitSpec::new("A2K", Rate::Control, vec![u(ch)], 1)));
            inputs[0] = u(3);
            if !name.ends_with("Pan2") {
                inputs[1] = u(4);
            }
        }
        let unit = units.len() as u32;
        units.push(UnitSpec::new(name, rate, inputs, outs));
        let out = |o| InputRef::Unit { unit, output: o };
        let mut outputs = vec![c(0.0)];
        if mode == 2 {
            units.extend(
                (0..outs).map(|o| UnitSpec::new("DC", Rate::Audio, vec![out(o as u32)], 1)),
            );
            outputs.extend((0..outs).map(|o| u(unit + 1 + o as u32)));
        } else {
            outputs.extend((0..outs).map(|o| out(o as u32)));
        }
        units.push(UnitSpec::new("Out", Rate::Audio, outputs, 0));
        let params = vec![Param::control("pos", 0.25), Param::control("level", 0.8)];
        controller.add_synthdef(SynthDef {
            name: "p".to_string(),
            params,
            units,
        });
        let node = controller
            .synth_new("p", ROOT_GROUP_ID, AddAction::Tail)
            .unwrap();
        let mut got = vec![];
        for b in 0..4 {
            match b {
                2 => controller.set_control(node, 0, -0.6).unwrap(),
                3 => controller.set_control(node, 1, -0.5).unwrap(),
                _ => {}
            }
            let input: Vec<f32> = (0..48 * 3)
                .map(|i| {
                    let k = b * 48 + i / 3;
                    [
                        ((k % 7) as f32 - 3.0) / 10.0,
                        ((k % 5) as f32 - 2.0) / 10.0,
                        ((k % 9) as f32 - 4.0) / 5.0,
                    ][i % 3]
                })
                .collect();
            let mut frames = [0.0f32; 96];
            world.fill_duplex(&mut frames, 2, &input, 3);
            for o in 0..outs {
                let picks: &[usize] = if mode == 2 { &[0] } else { &[0, 1, 31, 47] };
                got.extend(picks.iter().map(|&i| frames[2 * i + o].to_bits()));
            }
        }
        assert_eq!(got, expected, "{name} mode {mode}");
    }
}
