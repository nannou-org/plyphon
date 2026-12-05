//! Exercise the panning / spatial units with steady `DC` sources, checking the per-channel gains
//! scsynth produces, and pin each unit's samples against compiled scsynth.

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

/// A unit's signal inputs (host channels from 0), its controls (indices into `pans_match_scsynth`'s
/// params) and its output count.
fn layout(name: &str) -> (u32, &'static [u32], usize) {
    match name {
        "Pan2" | "LinPan2" => (1, &[0, 1], 2),
        "Balance2" => (2, &[0, 1], 2),
        "XFade2" => (2, &[0, 1], 1),
        "LinXFade2" => (2, &[0], 1),
        "Rotate2" => (2, &[0], 2),
        "Pan4" => (1, &[2, 0, 1], 4),
        "PanB" => (1, &[0, 3, 1], 4),
        "PanB2" => (1, &[0, 1], 3),
        "BiPanB2" => (2, &[0, 1], 3),
        "DecodeB2" => (3, &[3], 5),
        "PanAz" => (1, &[0, 1, 2, 3], 4),
        _ => unreachable!("{name}"),
    }
}

/// Samples 0, 1, 31 and 47 of each output over four 48-sample blocks, from compiled scsynth
/// (ad64eee, nova-simd SSE). Host channels are `(k % 7 - 3) / 10`, `(k % 5 - 2) / 10` and
/// `(k % 9 - 4) / 5` at frame `k`; the params are 0.25 (-0.6 from block 2), 0.8 (-0.5 from block
/// 3), 2.5 and 0.6. Mode 0 is audio rate, mode 1 audio rate with channel 2 as the first control,
/// mode 2 control rate, mode 3 audio rate with a first control of 3e9.
#[rustfmt::skip]
const PANS: [(&str, u32, &[u32]); 32] = [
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
    ("Rotate2", 0, &[
        0xbeb504f4, 0xbe593924, 0xbd90d0c3, 0x3e10d0c3, 0x3d90d0c2, 0x3d90d0c3, 0xbd90d0c3, 0xbe10d0c3,
        0x3e90d0c3, 0xbd90d0c2, 0x3d90d0c3, 0xbd90d0c3, 0xbe10d0c2, 0x3eb504f4, 0x3e593924, 0xbe593924,
        0x3d90d0c3, 0x3e52b90b, 0xbc2795c0, 0xbdbbbaeb, 0xbe593924, 0xbe4e9c2c, 0xbd950bd5, 0xbceb742a,
        0xbe62676d, 0x3e039bc3, 0x3e90ccef, 0x3e010053, 0x3d08d2a3, 0x3e810053, 0xbe6502dd, 0xbd839bc3,
    ]),
    ("Rotate2", 2, &[
        0xbeb504f4, 0x3d90d0c2, 0x3e90d0c3, 0xbe10d0c2, 0x3d90d0c3, 0xbe593924, 0xbe62676d, 0x3d08d2a3,
    ]),
    ("Rotate2", 3, &[
        0xbe99999a, 0xbe4ccccd, 0x00000000, 0x3e4ccccd, 0xbe4ccccd, 0xbdcccccd, 0xbdcccccd, 0x00000000,
        0x3e99999a, 0xbe99999a, 0xbdcccccd, 0x3dcccccd, 0x3dcccccd, 0x3e4ccccd, 0x3e4ccccd, 0xbe4ccccd,
        0x3e4ccccd, 0x3e99999a, 0xbe4ccccd, 0x00000000, 0xbdcccccd, 0x00000000, 0x00000000, 0x3dcccccd,
        0x3dcccccd, 0x3e4ccccd, 0xbe99999a, 0xbdcccccd, 0x3e4ccccd, 0xbe4ccccd, 0xbe4ccccd, 0xbdcccccd,
    ]),
    ("Pan4", 0, &[
        0x80000000, 0x80000000, 0x00000000, 0x00000000, 0xbe3ad413, 0xbdf91ac3, 0x00000000, 0x3df91ac3,
        0x80000000, 0x80000000, 0x00000000, 0x00000000, 0xbe1faa6a, 0xbdd4e338, 0x00000000, 0x3dd4e338,
        0x00000000, 0x80000000, 0x80000000, 0x00000000, 0x3e3ad413, 0xbe3ad413, 0xbd791ac3, 0x3d791ac3,
        0x00000000, 0x80000000, 0x80000000, 0x00000000, 0x3e1faa6a, 0xbe1faa6a, 0xbd54e338, 0x3d54e338,
        0x00000000, 0x00000000, 0x80000000, 0x00000000, 0x3df91ac3, 0x3e39d030, 0xbdcf24e0, 0x00000000,
        0x00000000, 0x00000000, 0x80000000, 0x00000000, 0x3dd4e338, 0x3e209312, 0xbdfa739d, 0x00000000,
        0x00000000, 0x00000000, 0x80000000, 0x80000000, 0x3d38222a, 0x3db1e657, 0x3bdaa946, 0x3cd9b322,
        0x00000000, 0x00000000, 0x80000000, 0x80000000, 0x3d87868f, 0x3e02f001, 0x3c20f06b, 0x3d203b2b,
    ]),
    ("Pan4", 2, &[
        0x80000000, 0xbe3ad413, 0x80000000, 0xbe1faa6a, 0x00000000, 0x3e3ad413, 0x00000000, 0x3e1faa6a,
        0x00000000, 0x3df91ac3, 0x00000000, 0x3dd4e338, 0x00000000, 0x3d382233, 0x00000000, 0x3d87869d,
    ]),
    ("PanB", 0, &[
        0xbe2dc751, 0xbde7b46b, 0x00000000, 0x3de7b46b, 0xbdcc7623, 0xbd884ec2, 0x00000000, 0x3d884ec2,
        0x3dcc7623, 0x3d884ec2, 0x80000000, 0xbd884ec2, 0xbe46bc3f, 0xbe047d7f, 0x00000000, 0x3e047d7f,
        0x3e2dc751, 0xbe2dc751, 0xbd67b46b, 0x3d67b46b, 0x3dcc7623, 0xbdcc7623, 0xbd084ec2, 0x3d084ec2,
        0xbdcc7623, 0x3dcc7623, 0x3d084ec2, 0xbd084ec2, 0x3e46bc3f, 0xbe46bc3f, 0xbd847d7f, 0x3d847d7f,
        0x3de7b46b, 0x3e2dc751, 0xbde7b46b, 0x00000000, 0x3d884ec2, 0x3dc657cd, 0xbb9dbd13, 0x80000000,
        0xbd884ec2, 0xbdc278cb, 0xbd0c4a2c, 0x00000000, 0x3e047d7f, 0x3e46bc3f, 0xbe047d7f, 0x00000000,
        0x3d67b46b, 0x3ddfdc50, 0x3c0992c8, 0x3d08f89f, 0xbc6defed, 0xbce5e1cd, 0xbb0d4664, 0xbc0ca7d1,
        0x3d375c57, 0x3db12737, 0x3bd9bd7c, 0x3cd8c92b, 0x3d847d7f, 0x3e00013f, 0x3c1d552a, 0x3d1ca462,
    ]),
    ("PanB", 2, &[
        0xbe2dc751, 0xbdcc7623, 0x3dcc7623, 0xbe46bc3f, 0x3e2dc751, 0x3dcc7623, 0xbdcc7623, 0x3e46bc3f,
        0x3de7b46b, 0x3d884ec2, 0xbd884ec2, 0x3e047d7f, 0x3d67b46b, 0xbc6defe0, 0x3d375c5b, 0x3d847d7f,
    ]),
    ("PanB2", 0, &[
        0xbe2dc751, 0xbde7b46b, 0x00000000, 0x3de7b46b, 0xbe2dc751, 0xbde7b46b, 0x00000000, 0x3de7b46b,
        0x3e2dc751, 0x3de7b46b, 0x80000000, 0xbde7b46b, 0x3e2dc751, 0xbe2dc751, 0xbd67b46b, 0x3d67b46b,
        0x3e2dc751, 0xbe2dc751, 0xbd67b46b, 0x3d67b46b, 0xbe2dc751, 0x3e2dc751, 0x3d67b46b, 0xbd67b46b,
        0x3de7b46b, 0x3e2dc751, 0xbde7b46b, 0x00000000, 0x3de7b46b, 0x3e28940a, 0xbc06115a, 0x80000000,
        0xbde7b46b, 0xbe2549be, 0xbd6e7950, 0x00000000, 0x3d67b46b, 0x3ddfdc50, 0x3c09931a, 0x3d08f8a7,
        0xbcca3b04, 0xbd43625a, 0xbb702632, 0xbc6f1875, 0x3d9bd82a, 0x3e169183, 0x3c3910c5, 0x3d3840e8,
    ]),
    ("PanB2", 2, &[
        0xbe2dc751, 0xbe2dc751, 0x3e2dc751, 0x3e2dc751, 0x3e2dc751, 0xbe2dc751, 0x3de7b46b, 0x3de7b46b,
        0xbde7b46b, 0x3d67b46b, 0xbcca3b03, 0x3d9bd82b,
    ]),
    ("BiPanB2", 0, &[
        0xbe90d0c3, 0xbe2dc751, 0xbd67b46b, 0x3de7b46b, 0xbd67b46d, 0xbd67b46b, 0x3d67b46b, 0x3de7b46b,
        0x3d67b46d, 0x3d67b46b, 0xbd67b46b, 0xbde7b46b, 0x3e67b46b, 0xbd67b46d, 0x3d67b46b, 0xbd67b46b,
        0x3de7b46d, 0xbe90d0c3, 0xbe2dc751, 0x3e2dc751, 0xbde7b46d, 0x3e90d0c3, 0x3e2dc751, 0xbe2dc751,
        0x3d67b46b, 0x3e2dc751, 0xbde7b46b, 0x3d67b46b, 0x3e2dc751, 0x3e28940a, 0xbc06115b, 0x3cbc5cf5,
        0xbe2dc751, 0xbe2549be, 0xbd6e7952, 0xbd962f21, 0x3e2dc751, 0x00000000, 0x3c6549f8, 0x3d88f89f,
        0x3cca3b0a, 0xbdc3625f, 0xbaa01984, 0x00000000, 0xbd9bd82e, 0x3e969187, 0x3b76c12e, 0x80000000,
    ]),
    ("BiPanB2", 2, &[
        0xbe90d0c3, 0xbd67b46d, 0x3d67b46d, 0x3e67b46b, 0x3de7b46d, 0xbde7b46d, 0x3d67b46b, 0x3e2dc751,
        0xbe2dc751, 0x3e2dc751, 0x3cca3b03, 0xbd9bd82b,
    ]),
    ("DecodeB2", 0, &[
        0xbf0f10a6, 0xbec4373e, 0xbd154af3, 0x3b93d8e0, 0xbddb42ee, 0xbd26c028, 0xbd3377b5, 0x3e737a86,
        0x3e4c4f3b, 0x3e26897e, 0x3c1980b5, 0x3eacfe74, 0xbd80969e, 0xbd5e113d, 0x3d4b2f63, 0x3e2a7bd5,
        0xbf080f66, 0xbec87d3e, 0x3cae6630, 0xbd21f8f4, 0x3e3872e3, 0xbe0e93aa, 0x3e548813, 0x3d87b7cc,
        0x3e9bb5fa, 0xbdfefa93, 0xbe02ab2d, 0xbd8550b6, 0x3e9a1b96, 0xbe6c693b, 0xbec4ad57, 0xbc0fd9a0,
        0x3e3342d4, 0xbe9f686b, 0xbe5480ae, 0x3e212a8a, 0x3dcd89bc, 0xbe826958, 0x3e21f492, 0x3e50a96e,
        0x3e77b002, 0x3ed5c210, 0xbeb18ddf, 0x3e9edb5a, 0x3aa48940, 0x3d8a74fc, 0x3b4b78c0, 0xbe18759a,
        0xbd3b0d58, 0xbda91224, 0x3e1cf173, 0xbecdf82a, 0x3e29f18a, 0x3e32b889, 0xbdd4a050, 0xbdcc43f9,
        0x3eaff644, 0x3ef797d2, 0xbed363a2, 0x3eae689d, 0xbe05561d, 0xbe0c1fb2, 0xbe91ef4f, 0xbe79ed1a,
        0x3eb3bbe2, 0x3e4b138e, 0xbe997a7f, 0xbc94e45c, 0x3ee3c84a, 0x3ee8e188, 0xbe46090d, 0x3e0a5bce,
        0x3cb1369e, 0x3e8e7487, 0xbde742e5, 0x3b81d124, 0xbeaae795, 0xbdb31862, 0xbe2d9f98, 0xbe6bea9c,
    ]),
    ("DecodeB2", 2, &[
        0xbf0f10a6, 0xbddb42ee, 0x3e4c4f3b, 0xbd80969e, 0xbf080f66, 0x3e3872e3, 0x3e9bb5fa, 0x3e9a1b96,
        0x3e3342d4, 0x3dcd89bc, 0x3e77b002, 0x3aa48940, 0xbd3b0d58, 0x3e29f18a, 0x3eaff644, 0xbe05561d,
        0x3eb3bbe2, 0x3ee3c84a, 0x3cb1369e, 0xbeaae795,
    ]),
    ("PanAz", 0, &[
        0xbd38618e, 0xbcf5d768, 0x00000000, 0x3cf5d768, 0xbe73d787, 0xbe228faf, 0x00000000, 0x3e228faf,
        0xbdd12102, 0xbd8b6b57, 0x00000000, 0x3d8b6b57, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x3d38618e, 0xbd38618e, 0xbc75d768, 0x3c75d768, 0x3e73d787, 0xbe73d787, 0xbda28faf, 0x3da28faf,
        0x3dd12102, 0xbdd12102, 0xbd0b6b57, 0x3d0b6b57, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x3cf5d768, 0x3d437571, 0xbdafee02, 0x00000000, 0x3e228faf, 0x3e6ec30a, 0xbd664b8a, 0x00000000,
        0x3d8b6b57, 0x3dccc5a8, 0xbcc582bd, 0x00000000, 0x00000000, 0x3b8f988c, 0xbdb97a5f, 0x00000000,
        0x3d6eb405, 0x3de69f42, 0x3c0dbaec, 0x3d0d1bc1, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x3d8f988c, 0x3e0abc0d, 0x3c2a8527, 0x3d29c5b0,
    ]),
    ("PanAz", 1, &[
        0xbd97ac43, 0xbdeeb405, 0x00000000, 0x3e1eaec3, 0x80000000, 0x80000000, 0x00000000, 0x3c22c163,
        0xbd98080d, 0x80000000, 0x00000000, 0x00000000, 0xbe75c290, 0xbe0f988c, 0x00000000, 0x3dafbb84,
        0x3e6e1224, 0xbe332810, 0x80000000, 0x3ccab567, 0x3e03a3e7, 0xbe574d91, 0xbd2fbb84, 0x3da3d70b,
        0x00000000, 0x80000000, 0xbd9eaec3, 0x3cca3b04, 0x3c7724a7, 0x80000000, 0xbba2c163, 0x00000000,
        0x00000000, 0x00000000, 0xbdeeb405, 0x00000000, 0x3e0f988c, 0x3e03cca3, 0x80000000, 0x00000000,
        0x3deeb405, 0x3e6e0624, 0x80000000, 0x00000000, 0x00000000, 0x3c742215, 0xbe0f988c, 0x00000000,
        0xbc7cc9c5, 0xbd953083, 0x3ddff214, 0x3d465a73, 0x00000000, 0x00000000, 0x3e06907b, 0x3b4b71bc,
        0xbc7d62c0, 0x00000000, 0x80000000, 0x80000000, 0xbd4ccccd, 0xbdb37eaf, 0x80000000, 0x3cdbaa65,
    ]),
    ("PanAz", 2, &[
        0xbd38618e, 0xbe73d787, 0xbdd12102, 0x00000000, 0x3d38618e, 0x3e73d787, 0x3dd12102, 0x00000000,
        0x3cf5d768, 0x3e228faf, 0x3d8b6b57, 0x00000000, 0x3d6eb405, 0x00000000, 0x00000000, 0x3d8f988c,
    ]),
];

#[test]
fn pans_match_scsynth() {
    let (u, c) = (
        |unit| InputRef::Unit { unit, output: 0 },
        InputRef::Constant,
    );
    for (name, mode, expected) in PANS {
        let (sigs, controls, outs) = layout(name);
        let (mut controller, _nrt, mut world) = engine(Options {
            block_size: 48,
            output_channels: outs,
            input_channels: 3,
            ..Options::default()
        });
        let mut units: Vec<_> = (0..3)
            .map(|ch| UnitSpec::new("In", Rate::Audio, vec![c((outs + ch) as f32)], 1))
            .collect();
        let mut inputs: Vec<_> = (0..sigs).map(u).collect();
        if mode == 2 {
            units.extend((0..sigs).map(|ch| UnitSpec::new("A2K", Rate::Control, vec![u(ch)], 1)));
            inputs = (3..3 + sigs).map(u).collect();
        }
        inputs.extend(controls.iter().map(|&p| InputRef::Param(p)));
        let first = inputs[sigs as usize];
        inputs[sigs as usize] = [first, u(2), first, c(3e9)][mode as usize];
        let rate = if mode == 2 {
            Rate::Control
        } else {
            Rate::Audio
        };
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
        let params = [("p0", 0.25), ("p1", 0.8), ("p2", 2.5), ("p3", 0.6)]
            .map(|(name, v)| Param::control(name, v))
            .to_vec();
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
            let mut frames = vec![0.0f32; 48 * outs];
            world.fill_duplex(&mut frames, outs, &input, 3);
            for o in 0..outs {
                let picks: &[usize] = if mode == 2 { &[0] } else { &[0, 1, 31, 47] };
                got.extend(picks.iter().map(|&i| frames[outs * i + o].to_bits()));
            }
        }
        assert_eq!(got, expected, "{name} mode {mode}");
    }
}
