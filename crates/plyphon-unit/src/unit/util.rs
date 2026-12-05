//! Utility units - plyphon's ports of scsynth's `MulAdd`, `Sum3`/`Sum4`, `Lag`, and `Amplitude`.

use bytemuck::{Pod, Zeroable};

use crate::error::BuildError;
use crate::unit::decay;
use crate::unit::filter::zap;
use crate::unit::io::sample_channel;
use crate::unit::registry::{BuildContext, UnitDef};
use crate::unit::{BuiltUnit, DoneAction, ProcessCtx, Unit, unit_spec};
use plyphon_dsp::math;
use plyphon_dsp::ops;
use plyphon_dsp::rate::Rate;

/// `ln(0.001)` - the decay target scsynth uses for its `-60 dB time` smoothing coefficients.
const LOG001: f32 = -6.907_755;

/// A first-order smoothing coefficient: the per-sample multiplier that decays to 0.001 over `time`
/// seconds (0 for an immediate response).
fn smoothing_coef(time: f32, sample_rate: f32) -> f32 {
    if time > 0.0 {
        math::exp(LOG001 / (time * sample_rate))
    } else {
        0.0
    }
}

/// `MulAdd.ar/kr(in, mul, add)`: `in * mul + add`, a fused scale-and-offset. `in` may be audio- or
/// control-rate; `mul`/`add` are taken at control rate.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct MulAdd {
    /// `0`/`1`: whether `in` is audio-rate.
    in_audio: u32,
}

impl MulAdd {
    const IN: usize = 0;
    const MUL: usize = 1;
    const ADD: usize = 2;
}

impl Unit for MulAdd {
    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let mul = ctx.ins.control(Self::MUL);
        let add = ctx.ins.control(Self::ADD);
        let out = ctx.outs.audio(0);
        if self.in_audio != 0 {
            for (o, &x) in out.iter_mut().zip(ctx.ins.audio(Self::IN)) {
                *o = x * mul + add;
            }
        } else {
            out.fill(ctx.ins.control(Self::IN) * mul + add);
        }
        DoneAction::Nothing
    }
}

/// Constructor for [`MulAdd`].
pub struct MulAddCtor;

impl UnitDef for MulAddCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        Ok(unit_spec(MulAdd {
            in_audio: (ctx.input_rates.first() == Some(&Rate::Audio)) as u32,
        }))
    }
}

/// `Sum3.ar/kr(in0, in1, in2)` / `Sum4.ar/kr(in0, in1, in2, in3)`: the sum of its inputs. scsynth's
/// SynthDef optimiser rewrites chains of additions into these, and `.sum`/`Mix` (and the class-library
/// macros `DynKlank`/`DynKlang`, which expand to a summed `Ringz`/`SinOsc` bank) depend on them. Each
/// input is read at its own rate.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Sum {
    /// How many inputs to add (3 for `Sum3`, 4 for `Sum4`).
    count: u32,
    /// `0`/`1`: whether the unit runs at audio rate.
    audio: u32,
}

impl Unit for Sum {
    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let n = self.count as usize;
        let ins = ctx.ins; // `Copy`; its slices are `'a`, so it coexists with the `&mut` output.
        if self.audio != 0 {
            for (i, o) in ctx.outs.audio(0).iter_mut().enumerate() {
                *o = (0..n).map(|k| sample_channel(&ins, k, i)).sum::<f32>();
            }
        } else {
            *ctx.outs.control(0) = (0..n).map(|k| ins.control(k)).sum::<f32>();
        }
        DoneAction::Nothing
    }
}

/// Constructor for [`Sum`] (`Sum3`/`Sum4`), parameterized by the input count.
pub struct SumCtor(pub u32);

impl UnitDef for SumCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() < self.0 as usize {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec(Sum {
            count: self.0,
            audio: (ctx.rate == Rate::Audio) as u32,
        }))
    }
}

/// `Lag.ar/kr(in, lagTime)`: a one-pole smoother that takes `lagTime` seconds to (mostly) reach a
/// new value - the standard way to de-zipper control changes.
///
/// A port of scsynth's `Lag_next` and `Lag_next_1`: the state and coefficient are `f64`, and a new
/// `lagTime` moves the coefficient across the block (`Lag_next`) or at once at one sample per block
/// (`Lag_next_1`). The constructor runs `Lag_next` for one sample from an unset `lagTime`.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Lag {
    b1: f64,
    y1: f64,
    lag_time: f32,
    /// `0`/`1`: whether `in` is audio-rate.
    in_audio: u32,
}

impl Lag {
    const IN: usize = 0;
    const TIME: usize = 1;

    /// `Lag_next`, ramping a new coefficient across the block, or `Lag_next_1` if not `ramp`.
    fn next(&mut self, ctx: &mut ProcessCtx<'_>, ramp: bool) {
        let lag = ctx.ins.control(Self::TIME);
        let (mut y1, mut b1) = (self.y1, self.b1);
        let mut b1_slope = 0.0;
        if lag != self.lag_time {
            self.b1 = if lag == 0.0 {
                0.0
            } else {
                math::exp(decay::LOG001 / (lag as f64 * ctx.own.sample_rate))
            };
            if ramp {
                b1_slope = (self.b1 - b1) * ctx.own.slope_factor;
            } else {
                b1 = self.b1;
            }
            self.lag_time = lag;
        }
        let x = ctx.ins.control(Self::IN) as f64;
        let audio = if self.in_audio != 0 {
            ctx.ins.audio(Self::IN)
        } else {
            &[]
        };
        for (i, o) in ctx.outs.audio(0).iter_mut().enumerate() {
            b1 += b1_slope;
            // An audio-rate unit holds a control-rate input over the block, where scsynth reads the
            // block from the input's scalar (undefined behaviour).
            let y0 = audio.get(i).map_or(x, |&x| x as f64);
            y1 = y0 + b1 * (y1 - y0);
            *o = y1 as f32;
        }
        self.y1 = zap(y1);
    }
}

impl Unit for Lag {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        // Start at the input value (scsynth's `m_y1 = ZIN0(0)`), then `Lag_next(unit, 1)`.
        self.y1 = ctx.ins.control(Self::IN) as f64;
        self.next(ctx, true);
        DoneAction::Nothing
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let ramp = ctx.outs.audio(0).len() != 1;
        self.next(ctx, ramp);
        DoneAction::Nothing
    }
}

/// Constructor for [`Lag`].
pub struct LagCtor;

impl UnitDef for LagCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        Ok(unit_spec(Lag {
            b1: 0.0,
            y1: 0.0,
            lag_time: f32::NAN, // scsynth's `uninitializedControl`
            in_audio: (ctx.input_rates.first() == Some(&Rate::Audio)) as u32,
        }))
    }
}

/// `Lag2`/`Lag3` (`in, lagTime`) and `LagUD`/`Lag2UD`/`Lag3UD` (`in, lagTimeU, lagTimeD`): one, two
/// or three one-pole stages in series, a port of scsynth's `Lag2_next_k`, `Lag3_next`, `LagUD_next`,
/// `Lag2UD_next` and `Lag3UD_next`. State and coefficients are `f64`, and a new lag time moves the
/// coefficients across the block. An up/down stage smooths with the rising coefficient when its
/// input is above it, except that `Lag3UD`'s third stage asks whether the first is above the second.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct LagCascade {
    y: [f64; 3],
    b1u: f64,
    b1d: f64,
    lag_u: f32,
    lag_d: f32,
    stages: u32,
    /// `0`/`1`: whether rising and falling have their own lag times.
    ud: u32,
    /// `0`/`1`: whether `in` is audio-rate.
    in_audio: u32,
    _pad: u32,
}

impl LagCascade {
    fn next(&mut self, ctx: &mut ProcessCtx<'_>) {
        let lag_u = ctx.ins.control(1);
        let lag_d = if self.ud != 0 {
            ctx.ins.control(2)
        } else {
            lag_u
        };
        let (mut b1u, mut b1d) = (self.b1u, self.b1d);
        let (mut b1u_slope, mut b1d_slope) = (0.0, 0.0);
        if lag_u != self.lag_u || lag_d != self.lag_d {
            let sr = ctx.own.sample_rate;
            let coef = |lag: f32| {
                if lag == 0.0 {
                    0.0
                } else {
                    math::exp(decay::LOG001 / (lag as f64 * sr))
                }
            };
            (self.b1u, self.b1d) = (coef(lag_u), coef(lag_d));
            b1u_slope = (self.b1u - b1u) * ctx.own.slope_factor;
            b1d_slope = (self.b1d - b1d) * ctx.own.slope_factor;
            (self.lag_u, self.lag_d) = (lag_u, lag_d);
        }
        let x = ctx.ins.control(0) as f64;
        let audio = if self.in_audio != 0 {
            ctx.ins.audio(0)
        } else {
            &[]
        };
        let mut y = self.y;
        for (i, o) in ctx.outs.audio(0).iter_mut().enumerate() {
            b1u += b1u_slope;
            b1d += b1d_slope;
            // A control-rate input held over the block, as in `Lag` (undefined behaviour in scsynth).
            let mut x = audio.get(i).map_or(x, |&x| x as f64);
            for k in 0..self.stages as usize {
                let rising = if k == 2 { y[0] > y[1] } else { x > y[k] };
                let b1 = if rising { b1u } else { b1d };
                y[k] = x + b1 * (y[k] - x);
                x = y[k];
            }
            *o = x as f32;
        }
        self.y = y.map(zap);
    }
}

impl Unit for LagCascade {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        // The constructors start every stage at the input, then calc one sample.
        self.y = [ctx.ins.control(0) as f64; 3];
        self.next(ctx);
        DoneAction::Nothing
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.next(ctx);
        DoneAction::Nothing
    }
}

/// Constructor for [`LagCascade`]: `Lag2` and `Lag3` with `stages` 2 and 3, `LagUD`, `Lag2UD` and
/// `Lag3UD` with `ud` and `stages` 1 to 3.
pub struct LagCascadeCtor {
    /// Number of one-pole stages.
    pub stages: u32,
    /// Whether rising and falling have their own lag times.
    pub ud: bool,
}

impl UnitDef for LagCascadeCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() < 2 + self.ud as usize {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec(LagCascade {
            y: [0.0; 3],
            b1u: 0.0,
            b1d: 0.0,
            lag_u: f32::NAN, // scsynth's `uninitializedControl`
            lag_d: f32::NAN,
            stages: self.stages,
            ud: self.ud as u32,
            in_audio: (ctx.input_rates.first() == Some(&Rate::Audio)) as u32,
            _pad: 0,
        }))
    }
}

/// `Amplitude.ar/kr(in, attackTime, releaseTime)`: an amplitude follower tracking the peak magnitude
/// of `in`, rising with `attackTime` and falling with `releaseTime` (both default 0.01 s).
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Amplitude {
    attack_time: f32,
    release_time: f32,
    attack_coef: f32,
    release_coef: f32,
    prev: f32,
}

impl Amplitude {
    const IN: usize = 0;
    const ATTACK: usize = 1;
    const RELEASE: usize = 2;
}

impl Unit for Amplitude {
    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        // The follower steps once per *input* sample: at the audio rate for an audio input - a kr
        // instance still consumes the whole block (scsynth's `Amplitude_next_atok`) - else at the
        // unit's own rate.
        let in_audio = ctx.ins.rate(Self::IN) == Rate::Audio;
        let sample_rate = if in_audio {
            ctx.audio.sample_rate
        } else {
            ctx.own.sample_rate
        } as f32;
        let attack = if ctx.ins.len() > Self::ATTACK {
            ctx.ins.control(Self::ATTACK)
        } else {
            0.01
        };
        let release = if ctx.ins.len() > Self::RELEASE {
            ctx.ins.control(Self::RELEASE)
        } else {
            0.01
        };
        if attack != self.attack_time {
            self.attack_coef = smoothing_coef(attack, sample_rate);
            self.attack_time = attack;
        }
        if release != self.release_time {
            self.release_coef = smoothing_coef(release, sample_rate);
            self.release_time = release;
        }
        let (attack_coef, release_coef) = (self.attack_coef, self.release_coef);
        let mut prev = self.prev;
        // Rise quickly (attack) when the level grows, fall slowly (release) when it shrinks.
        let step = |prev: &mut f32, x: f32| {
            let val = x.abs();
            let coef = if val < *prev {
                release_coef
            } else {
                attack_coef
            };
            *prev = coef * (*prev - val) + val;
        };
        let out = ctx.outs.audio(0);
        if in_audio && out.len() < ctx.ins.audio(Self::IN).len() {
            // A kr instance over an audio input still consumes every input sample and publishes
            // the final follower value.
            for &x in ctx.ins.audio(Self::IN) {
                step(&mut prev, x);
            }
            out[0] = prev;
        } else if in_audio {
            for (o, &x) in out.iter_mut().zip(ctx.ins.audio(Self::IN)) {
                step(&mut prev, x);
                *o = prev;
            }
        } else {
            let x = ctx.ins.control(Self::IN);
            for o in out.iter_mut() {
                step(&mut prev, x);
                *o = prev;
            }
        }
        self.prev = ops::zapgremlins(prev);
        DoneAction::Nothing
    }
}

/// Constructor for [`Amplitude`].
pub struct AmplitudeCtor;

impl UnitDef for AmplitudeCtor {
    fn build(&self, _ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        Ok(unit_spec(Amplitude {
            attack_time: -1.0,
            release_time: -1.0,
            attack_coef: 0.0,
            release_coef: 0.0,
            prev: 0.0,
        }))
    }
}
