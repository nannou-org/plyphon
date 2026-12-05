//! Resonant biquad filters - plyphon's ports of scsynth's `RLPF`, `RHPF`, `BPF`, `BRF`, `Resonz` and
//! `Ringz`.
//!
//! Each is a two-pole/two-zero section carrying two samples of feedback history, with coefficients
//! derived from a centre frequency and a second parameter (reciprocal-Q, bandwidth, or ring time).
//! As scsynth's `*_next`, a block whose parameters changed moves the coefficients from the old to the
//! new values in steps of three samples (`mFilterLoops`), the last `mFilterRemain` samples using the
//! final step. At one sample per block and in the constructor, `RLPF`, `RHPF`, `BPF` and `BRF` take
//! the new coefficients at once (`*_next_1`); `Resonz` and `Ringz` have no such calc, so there the new
//! coefficients apply from the next block. State is `f64`, flushed with `zap` (scsynth's
//! `zapgremlins`).

use bytemuck::{Pod, Zeroable};

use crate::error::BuildError;
use crate::unit::decay::decay_coef;
use crate::unit::filter::zap;
use crate::unit::registry::{BuildContext, UnitDef};
use crate::unit::{BuiltUnit, DoneAction, ProcessCtx, Unit, unit_spec};
use plyphon_dsp::math;
use plyphon_dsp::rate::Rate;

/// Which resonant filter a [`Resonant`] is.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum ResonantKind {
    /// `RLPF.ar(in, freq, rq)`: a resonant low-pass with reciprocal-Q `rq`.
    Rlpf,
    /// `RHPF.ar(in, freq, rq)`: a resonant high-pass with reciprocal-Q `rq`.
    Rhpf,
    /// `BPF.ar(in, freq, rq)`: a band-pass of bandwidth `rq * freq`.
    Bpf,
    /// `BRF.ar(in, freq, rq)`: a band-reject of bandwidth `rq * freq`.
    Brf,
    /// `Resonz.ar(in, freq, bwr)`: a resonator with bandwidth-ratio `bwr`.
    Resonz,
    /// `Ringz.ar(in, freq, decayTime)`: a resonator ringing down -60 dB over `decayTime`.
    Ringz,
}

/// `RLPF`, `RHPF`, `BPF`, `BRF`, `Resonz` or `Ringz` (`in, freq, param`).
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Resonant {
    /// `a0, b1, b2` (`BRF`: `a0, a1, b2`).
    coefs: [f64; 3],
    y1: f64,
    y2: f64,
    freq: f32,
    param: f32,
    kind: u32,
    /// `1` when the unit computes one sample per block (`mBufLength == 1`).
    one: u32,
}

impl Resonant {
    fn kind(&self) -> ResonantKind {
        match self.kind {
            0 => ResonantKind::Rlpf,
            1 => ResonantKind::Rhpf,
            2 => ResonantKind::Bpf,
            3 => ResonantKind::Brf,
            4 => ResonantKind::Resonz,
            _ => ResonantKind::Ringz,
        }
    }

    /// Whether this filter has a `*_next_1` calc.
    fn has_next_1(&self) -> bool {
        !matches!(self.kind(), ResonantKind::Resonz | ResonantKind::Ringz)
    }

    /// The coefficients for `freq` and `param`, as `*_next` computes them (`*_next_1` if `next_1`).
    fn coefs(&self, ctx: &ProcessCtx<'_>, freq: f32, param: f32, next_1: bool) -> [f64; 3] {
        let pfreq = freq as f64 * ctx.own.radians_per_sample;
        match self.kind() {
            ResonantKind::Rlpf | ResonantKind::Rhpf => {
                // `RLPF_next` clamps in double, the others with `0.001f`.
                let qres = if self.kind() == ResonantKind::Rlpf && !next_1 {
                    if 0.001 > param as f64 {
                        0.001
                    } else {
                        param as f64
                    }
                } else {
                    (if 0.001f32 > param { 0.001f32 } else { param }) as f64
                };
                let d = math::tan(pfreq * qres * 0.5);
                let c = (1.0 - d) / (1.0 + d);
                let b1 = (1.0 + c) * math::cos(pfreq);
                let a0 = if self.kind() == ResonantKind::Rlpf {
                    (1.0 + c - b1) * 0.25
                } else {
                    (1.0 + c + b1) * 0.25
                };
                [a0, b1, -c]
            }
            ResonantKind::Bpf | ResonantKind::Brf => {
                let pbw = param as f64 * pfreq * 0.5;
                let d = 2.0 * math::cos(pfreq);
                if self.kind() == ResonantKind::Bpf {
                    let c = 1.0 / math::tan(pbw);
                    let a0 = 1.0 / (1.0 + c);
                    [a0, c * d * a0, (1.0 - c) * a0]
                } else {
                    let c = math::tan(pbw);
                    let a0 = 1.0 / (1.0 + c);
                    [a0, -d * a0, (1.0 - c) * a0]
                }
            }
            ResonantKind::Resonz | ResonantKind::Ringz => {
                let resonz = self.kind() == ResonantKind::Resonz;
                let r = if resonz {
                    1.0 - pfreq * param as f64 * 0.5
                } else {
                    decay_coef(param, ctx.own.sample_rate)
                };
                let (two_r, r2) = (2.0 * r, r * r);
                let cost = (two_r * math::cos(pfreq)) / (1.0 + r2);
                let a0 = if resonz { (1.0 - r2) * 0.5 } else { 0.5 };
                [a0, two_r * cost, -r2]
            }
        }
    }

    /// One sample through the section: the new state `y0` and the output.
    fn step(&self, [a0, b1, b2]: [f64; 3], x: f64, y1: f64, y2: f64) -> (f64, f64) {
        match self.kind() {
            ResonantKind::Rlpf | ResonantKind::Rhpf => {
                let y0 = a0 * x + b1 * y1 + b2 * y2;
                let two_y1 = if self.kind() == ResonantKind::Rlpf {
                    2.0 * y1
                } else {
                    -(2.0 * y1)
                };
                (y0, y0 + two_y1 + y2)
            }
            ResonantKind::Brf => {
                let ay = b1 * y1;
                let y0 = x - ay - b2 * y2;
                (y0, a0 * (y0 + y2) + ay)
            }
            _ => {
                let y0 = x + b1 * y1 + b2 * y2;
                (y0, a0 * (y0 - y2))
            }
        }
    }

    /// `*_next` over `loops` steps of three samples and `remain` more, or `*_next_1` if `next_1`.
    fn next(&mut self, ctx: &mut ProcessCtx<'_>, next_1: bool, loops: usize, remain: usize) {
        let (freq, param) = (ctx.ins.control(1), ctx.ins.control(2));
        let mut coefs = self.coefs;
        let mut slope = [0.0; 3];
        if freq != self.freq || param != self.param {
            let next = self.coefs(ctx, freq, param, next_1);
            let filter_slope = if loops == 0 { 0.0 } else { 1.0 / loops as f64 };
            slope = core::array::from_fn(|k| (next[k] - coefs[k]) * filter_slope);
            if next_1 {
                coefs = next;
            }
            (self.coefs, self.freq, self.param) = (next, freq, param);
        }
        let (mut y1, mut y2) = (self.y1, self.y2);
        // An audio-rate unit over a control-rate input writes one sample: scsynth reads the block
        // from the input's scalar (undefined behaviour).
        let samples = ctx.outs.audio(0).iter_mut().zip(ctx.ins.signal(0));
        for (i, (o, &x)) in samples.enumerate().take(loops * 3 + remain) {
            let (y0, out) = self.step(coefs, x as f64, y1, y2);
            (*o, y2, y1) = (out as f32, y1, y0);
            if i % 3 == 2 && i < loops * 3 {
                coefs = core::array::from_fn(|k| coefs[k] + slope[k]);
            }
        }
        (self.y1, self.y2) = (zap(y1), zap(y2));
    }
}

impl Unit for Resonant {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        // `RLPF_Ctor` and its kin run `*_next_1(unit, 1)`; `Resonz_Ctor` and `Ringz_Ctor` run
        // `*_next` for one sample with no full steps (`PUSH_LOOPVALS`).
        self.next(ctx, self.has_next_1(), 0, 1);
        DoneAction::Nothing
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let len = ctx.outs.audio(0).len();
        let next_1 = self.one != 0 && self.has_next_1();
        self.next(ctx, next_1, len / 3, len % 3);
        DoneAction::Nothing
    }
}

/// Constructor for a [`Resonant`] of `.0`'s kind.
pub struct ResonantCtor(pub ResonantKind);

impl UnitDef for ResonantCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() < 3 {
            return Err(BuildError::WrongInputCount);
        }
        let one = ctx.rate != Rate::Audio || ctx.audio.block_size == 1;
        Ok(unit_spec(Resonant {
            coefs: [
                if self.0 == ResonantKind::Ringz {
                    0.5
                } else {
                    0.0
                },
                0.0,
                0.0,
            ],
            y1: 0.0,
            y2: 0.0,
            freq: f32::NAN, // scsynth's `uninitializedControl`
            param: f32::NAN,
            kind: self.0 as u32,
            one: one as u32,
        }))
    }
}
